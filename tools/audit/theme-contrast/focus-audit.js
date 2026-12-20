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
  isStaleNodeError,
  queryTaggedNode,
  prepareSeededTab,
  TabSettleTimeout,
} = require('./seed-project');

const THEMES = ['light', 'night', 'super-night', 'cyberpunk', 'bread', 'leek', 'pc98', 'pc98-dark'];
const TABS = ['home', 'setup', 'script', 'voices', 'audio', 'designer', 'casting',
  'preparer', 'dataset-builder', 'training', 'voicelab', 'editor', 'reports'];
const REQUIRED_FOCUS_SELECTORS = ['.task-guide-card', '.help-disabled-control'];
const MAX_TAB_SCAN_ATTEMPTS = 3;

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

function splitTopLevelCommas(value) {
  const parts = [];
  let depth = 0;
  let start = 0;
  const text = String(value || '');
  for (let i = 0; i < text.length; i++) {
    const ch = text[i];
    if (ch === '(') {
      depth += 1;
    } else if (ch === ')') {
      depth = Math.max(0, depth - 1);
    } else if (ch === ',' && depth === 0) {
      parts.push(text.slice(start, i).trim());
      start = i + 1;
    }
  }
  const tail = text.slice(start).trim();
  if (tail) {
    parts.push(tail);
  }
  return parts;
}

function parseBoxShadows(boxShadow) {
  if (!boxShadow || boxShadow === 'none') {
    return [];
  }
  const shadows = [];
  const insetToken = /(?:^|\s)inset(?=\s|$)/i;
  for (const raw of splitTopLevelCommas(boxShadow)) {
    const inset = insetToken.test(raw);
    const colorMatch = raw.match(/rgba?\([^)]+\)/i);
    if (!colorMatch) {
      shadows.push({ inset, unparseable: true });
      continue;
    }
    const color = parseRgba(colorMatch[0]);
    if (!color) {
      shadows.push({ inset, unparseable: true });
      continue;
    }
    const remainder = raw
      .replace(colorMatch[0], ' ')
      .replace(insetToken, ' ')
      .trim();
    const tokens = remainder ? remainder.split(/\s+/) : [];
    if (tokens.length < 2 || tokens.length > 4) {
      shadows.push({ inset, unparseable: true });
      continue;
    }
    const lengths = [];
    let validLengths = true;
    for (const token of tokens) {
      if (!/^-?(?:\d+\.?\d*|\.\d+)(?:px)?$/i.test(token)) {
        validLengths = false;
        break;
      }
      lengths.push(parseFloat(token));
    }
    if (!validLengths) {
      shadows.push({ inset, unparseable: true });
      continue;
    }
    shadows.push({
      inset,
      unparseable: false,
      color,
      offsetX: lengths[0],
      offsetY: lengths[1],
      blur: lengths.length >= 3 ? lengths[2] : 0,
      spread: lengths.length >= 4 ? lengths[3] : 0,
    });
  }
  return shadows;
}

function evaluateBandSurface(shadows, surfaceBg, outlineRgba, reachesEdge) {
  const collarColors = [];
  const occludingColors = [];
  let interrupted = false;
  for (const shadow of shadows) {
    if (shadow.inset) {
      continue;
    }
    if (shadow.unparseable) {
      return { bg: surfaceBg, contrast: 1, obscured: true };
    }
    if (shadow.color.a <= 0) {
      continue;
    }
    if (shadow.blur !== 0) {
      // Chromium/Skia expands a CSS blur radius (2 * sigma) by ~3 * sigma = 1.5 * blur.
      const maxBlurReach = shadow.spread
        + Math.ceil(shadow.blur * 1.5)
        + Math.max(Math.abs(shadow.offsetX), Math.abs(shadow.offsetY));
      if (!reachesEdge(maxBlurReach)) {
        continue;
      }
      return { bg: surfaceBg, contrast: 1, obscured: true };
    }
    if (!interrupted && (shadow.offsetX !== 0 || shadow.offsetY !== 0)) {
      collarColors.length = 0;
      interrupted = true;
    }
    const minReach = shadow.spread - Math.max(Math.abs(shadow.offsetX), Math.abs(shadow.offsetY));
    if (!reachesEdge(minReach)) {
      continue;
    }
    if (!interrupted) {
      collarColors.push(shadow.color);
    }
    occludingColors.push(shadow.color);
    if (shadow.color.a >= 0.999) {
      break;
    }
  }
  let bestBg = collarColors.length ? flattenLayers([...collarColors, surfaceBg]) : surfaceBg;
  let bestContrast = ratio(compositeColor(outlineRgba, bestBg), bestBg);
  if (interrupted && occludingColors.length > 0) {
    const occludingBg = flattenLayers([...occludingColors, surfaceBg]);
    const occludingContrast = ratio(compositeColor(outlineRgba, occludingBg), occludingBg);
    if (occludingContrast != null && (bestContrast == null || occludingContrast < bestContrast)) {
      bestBg = occludingBg;
      bestContrast = occludingContrast;
    }
  }
  return { bg: bestBg, contrast: bestContrast, obscured: false };
}

function evaluateFocusStyle(style) {
  const outlineWidth = parseFloat(style.outlineWidth) || 0;
  const outlineOffset = parseFloat(style.outlineOffset) || 0;
  const hasOutline = style.outlineStyle !== 'none' && outlineWidth > 0;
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
  // The outline hides its own band. Sample just outside each visible edge,
  // walking shadows front to back in CSS paint order so reaching blurred or
  // unparseable outer shadows fail closed (1.00:1) instead of falling back to
  // the parent surface, and earlier offset shadows fail closed against later collars.
  const shadows = outlineOffset >= 0 ? parseBoxShadows(style.boxShadow) : [];
  const outerEdge = outlineOffset + outlineWidth;
  const edgeChecks = [(reach) => reach > outerEdge];
  if (outlineOffset > 0) {
    edgeChecks.push((reach) => reach >= outlineOffset);
  }
  let evaluatedSurfaceBg = surfaceBg;
  let r = null;
  let obscured = false;
  for (const reachesEdge of edgeChecks) {
    const band = evaluateBandSurface(shadows, surfaceBg, outlineRgba, reachesEdge);
    if (band.contrast != null && (r == null || band.contrast > r)) {
      evaluatedSurfaceBg = band.bg;
      r = band.contrast;
      obscured = Boolean(band.obscured);
    }
  }
  if (r == null) {
    return { ok: false, reason: 'translucent outline color (ratio undeterminable)', surfaceBg: evaluatedSurfaceBg, ratio: null };
  }
  if (r < 3) {
    const reason = obscured
      ? `outline band obscured by blurred or unparseable outer shadow (worst-case contrast ${r.toFixed(2)} < 3)`
      : `outline contrast ${r.toFixed(2)} < 3 against surrounding surface`;
    return {
      ok: false,
      reason,
      surfaceBg: evaluatedSurfaceBg,
      ratio: r,
    };
  }
  return { ok: true, reason: null, surfaceBg: evaluatedSurfaceBg, ratio: r };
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
  const findings = [];
  const requiredChecked = Object.fromEntries(REQUIRED_FOCUS_SELECTORS.map((s) => [s, 0]));
  const requiredCheckedByTheme = {};
  const checkedByTab = Object.fromEntries(TABS.map((t) => [t, 0]));
  const seededCoverage = Object.fromEntries(REQUIRED_SEEDED_SELECTORS.map((s) => [s, 0]));
  const seededCoverageByTheme = {};
  let checked = 0;

  try {
    const page = await browser.newPage();
    await page.setViewport({ width: 1600, height: 1200 });
    const response = await page.goto(URL, { waitUntil: 'domcontentloaded', timeout: 60000 });
    if (!response.ok()) {
      throw new Error(`app returned ${response.status()}`);
    }
    if (typeof page.addScriptTag === 'function') {
      await page.addScriptTag({
        content: [
          'window.__aa2FocusAuditHelpers = (() => {',
          parseRgba.toString(),
          collectBackgroundLayers.toString(),
          'return { parseRgba, collectBackgroundLayers };',
          '})();',
        ].join('\n'),
      });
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
        const isSeededTab = Object.prototype.hasOwnProperty.call(SEEDED_TABS, tab);
        let scanCompleted = false;
        let timeoutReason = null;
        for (let attempt = 1; attempt <= MAX_TAB_SCAN_ATTEMPTS; attempt++) {
          const waitMs = attempt === 1 && theme === THEMES[0] ? 5000 : 3000;
          try {
            await prepareSeededTab(page, tab, { timeoutMs: isSeededTab ? waitMs : 1000 });
          } catch (error) {
            if (!(error instanceof TabSettleTimeout)) {
              throw error;
            }
            timeoutReason = error.message;
            break;
          }
          const tabCoverage = await collectSeededCoverage(page, tab);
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

          const tabFindings = [];
          const tabRequiredCounts = Object.fromEntries(REQUIRED_FOCUS_SELECTORS.map((s) => [s, 0]));
          let tabChecked = 0;
          let staleDuringTab = false;
          const { root } = await cdp.send('DOM.getDocument');
          for (let i = 0; i < controls.length; i++) {
            let nodeId = 0;
            try {
              nodeId = await queryTaggedNode(cdp, root, `[data-focus-audit-id="${i}"]`);
            } catch (error) {
              if (isStaleNodeError(error)) {
                staleDuringTab = true;
                break;
              }
              throw error;
            }
            let forced = false;
            let style = null;
            try {
              await cdp.send('CSS.forcePseudoState', { nodeId, forcedPseudoClasses: ['focus-visible'] });
              forced = true;
              style = await page.evaluate((i) => {
                const el = document.querySelector(`[data-focus-audit-id="${i}"]`);
                if (!el) {
                  return null;
                }
                const s = getComputedStyle(el);
                const collector = (typeof window !== 'undefined' && window.__aa2FocusAuditHelpers)
                  ? window.__aa2FocusAuditHelpers.collectBackgroundLayers
                  : collectBackgroundLayers;
                const outlineOffsetValue = parseFloat(s.outlineOffset) || 0;
                const ownLayers = collector(el, getComputedStyle, { includeSelf: true });
                const surfaceLayers = collector(el, getComputedStyle, { includeSelf: outlineOffsetValue < 0 });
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
            } catch (error) {
              if (isStaleNodeError(error)) {
                staleDuringTab = true;
                break;
              }
              throw error;
            } finally {
              if (forced) {
                try {
                  await cdp.send('CSS.forcePseudoState', { nodeId, forcedPseudoClasses: [] });
                } catch (clearError) {
                  if (isStaleNodeError(clearError)) {
                    staleDuringTab = true;
                  } else {
                    throw clearError;
                  }
                }
              }
            }
            if (staleDuringTab || !style) {
              staleDuringTab = true;
              break;
            }
            tabChecked += 1;
            if (controls[i].selector) {
              tabRequiredCounts[controls[i].selector] += 1;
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
              tabFindings.push(finding);
            }
          }

          if (!staleDuringTab) {
            for (const [sel, count] of Object.entries(tabCoverage)) {
              themeSeededCoverage[sel] += count;
              seededCoverage[sel] += count;
            }
            checked += tabChecked;
            checkedByTab[tab] += tabChecked;
            for (const [sel, count] of Object.entries(tabRequiredCounts)) {
              requiredChecked[sel] += count;
              themeRequiredChecked[sel] += count;
            }
            findings.push(...tabFindings);
            scanCompleted = true;
            break;
          }
        }

        if (!scanCompleted) {
          findings.push({
            theme,
            tab,
            control: { tag: 'tab-scan', id: null, selector: null, text: '' },
            reason: timeoutReason || `DOM replaced during focus scan after ${MAX_TAB_SCAN_ATTEMPTS} attempts (stale node ID)`,
          });
        }
      }
      requiredCheckedByTheme[theme] = themeRequiredChecked;
      seededCoverageByTheme[theme] = themeSeededCoverage;
      findings.push(...findMissingRequiredSelectors(theme, REQUIRED_FOCUS_SELECTORS, themeRequiredChecked));
      if (requireSeeded) {
        findings.push(...findMissingSeededSelectors(theme, REQUIRED_SEEDED_SELECTORS, themeSeededCoverage));
      }
    }
  } finally {
    await browser.close();
  }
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
  MAX_TAB_SCAN_ATTEMPTS,
  findMissingRequiredSelectors,
  parseRgba,
  compositeColor,
  flattenLayers,
  luminance,
  ratio,
  collectBackgroundLayers,
  parseBoxShadows,
  evaluateFocusStyle,
  runAudit,
};
