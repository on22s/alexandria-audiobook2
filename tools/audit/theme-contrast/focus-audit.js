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
  const text = String(color || '').trim();
  const numToken = /^[+-]?(?:\d+\.?\d*|\.\d+)(?:e[+-]?\d+)?%?$/i;
  const parseAlpha = (tok) => {
    if (!numToken.test(tok)) {
      return NaN;
    }
    const raw = tok.endsWith('%') ? parseFloat(tok) / 100 : parseFloat(tok);
    return Math.min(1, Math.max(0, raw));
  };
  const rgbMatch = text.match(/^rgba?\(([^)]+)\)$/i);
  if (rgbMatch) {
    const rgbBody = rgbMatch[1].trim();
    if (/\/\s*$/.test(rgbBody)) {
      return null;
    }
    const parts = rgbBody.split(/[,\s/]+/).filter(Boolean);
    if (parts.length < 3 || parts.length > 4) {
      return null;
    }
    const channels = [];
    for (let i = 0; i < 3; i++) {
      if (!numToken.test(parts[i])) {
        return null;
      }
      const raw = parts[i].endsWith('%') ? parseFloat(parts[i]) * 2.55 : parseFloat(parts[i]);
      channels.push(Math.min(255, Math.max(0, raw)));
    }
    const alpha = parts.length === 4 ? parseAlpha(parts[3]) : 1;
    if (Number.isNaN(alpha)) {
      return null;
    }
    return { r: channels[0], g: channels[1], b: channels[2], a: alpha };
  }
  const srgbMatch = text.match(/^color\(\s*srgb\s+([^)]+)\)$/i);
  if (srgbMatch) {
    const body = srgbMatch[1].trim();
    const slashParts = body.split('/');
    if (slashParts.length > 2) {
      return null;
    }
    const rgbTokens = slashParts[0].trim().split(/\s+/).filter(Boolean);
    if (rgbTokens.length !== 3) {
      return null;
    }
    const channels = [];
    for (let i = 0; i < 3; i++) {
      if (!numToken.test(rgbTokens[i])) {
        return null;
      }
      const raw = rgbTokens[i].endsWith('%') ? parseFloat(rgbTokens[i]) / 100 : parseFloat(rgbTokens[i]);
      channels.push(Math.min(1, Math.max(0, raw)) * 255);
    }
    let alpha = 1;
    if (slashParts.length === 2) {
      const alphaTok = slashParts[1].trim();
      if (!alphaTok) {
        return null;
      }
      alpha = parseAlpha(alphaTok);
      if (Number.isNaN(alpha)) {
        return null;
      }
    }
    return { r: channels[0], g: channels[1], b: channels[2], a: alpha };
  }
  return null;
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

function splitTopLevelTokens(value) {
  const tokens = [];
  let depth = 0;
  let start = -1;
  const text = String(value || '');
  for (let i = 0; i < text.length; i++) {
    const ch = text[i];
    if (ch === '(') {
      if (start === -1) {
        start = i;
      }
      depth += 1;
    } else if (ch === ')') {
      depth -= 1;
      if (depth < 0) {
        return null;
      }
    } else if (/\s/.test(ch) && depth === 0) {
      if (start !== -1) {
        tokens.push(text.slice(start, i));
        start = -1;
      }
    } else if (start === -1) {
      start = i;
    }
  }
  if (depth !== 0) {
    return null;
  }
  if (start !== -1) {
    tokens.push(text.slice(start));
  }
  return tokens;
}

function parseModernColorAlpha(token) {
  const m = String(token || '').trim().match(/^(?:oklch|oklab|lab|lch|color|hsla?|hwb)\(([^()]+)\)$/i);
  if (!m) {
    return null;
  }
  const body = m[1].trim();
  const slashParts = body.split('/');
  if (!slashParts[0].trim()) {
    return null;
  }
  if (slashParts.length === 1) {
    return 1;
  }
  if (slashParts.length !== 2) {
    return null;
  }
  const alphaTok = slashParts[1].trim();
  if (!/^[+-]?(?:\d+\.?\d*|\.\d+)(?:e[+-]?\d+)?%?$/i.test(alphaTok)) {
    return null;
  }
  const raw = alphaTok.endsWith('%') ? parseFloat(alphaTok) / 100 : parseFloat(alphaTok);
  return Math.min(1, Math.max(0, raw));
}

function erfc(x) {
  const absX = Math.abs(x);
  const t = 1 / (1 + 0.3275911 * absX);
  const poly = t * (0.254829592
    + t * (-0.284496736
      + t * (1.421413741
        + t * (-1.453152027 + t * 1.061405429))));
  const tail = poly * Math.exp(-(absX * absX));
  return x >= 0 ? tail : 2 - tail;
}

function parseBoxShadows(boxShadow) {
  if (!boxShadow || boxShadow === 'none') {
    return [];
  }
  const shadows = [];
  const lengthToken = /^-?(?:\d+\.?\d*|\.\d+)(?:px)?$/i;
  for (const raw of splitTopLevelCommas(boxShadow)) {
    const tokens = splitTopLevelTokens(raw);
    if (!tokens || tokens.length === 0) {
      shadows.push({ inset: false, unparseable: true, hasGeometry: false, alpha: null });
      continue;
    }
    let inset = false;
    let duplicateInset = false;
    const lengths = [];
    let inLengths = false;
    let finishedLengths = false;
    let nonContiguousLengths = false;
    const colorTokens = [];
    for (const token of tokens) {
      if (token.toLowerCase() === 'inset') {
        if (inset) {
          duplicateInset = true;
        }
        inset = true;
        if (inLengths) {
          inLengths = false;
          finishedLengths = true;
        }
        continue;
      }
      if (lengthToken.test(token)) {
        if (finishedLengths) {
          nonContiguousLengths = true;
        }
        inLengths = true;
        lengths.push(parseFloat(token));
        continue;
      }
      if (inLengths) {
        inLengths = false;
        finishedLengths = true;
      }
      colorTokens.push(token);
    }
    if (duplicateInset || nonContiguousLengths || lengths.length < 2 || lengths.length > 4 || colorTokens.length > 1) {
      shadows.push({ inset, unparseable: true, hasGeometry: false, alpha: null });
      continue;
    }
    const blur = lengths.length >= 3 ? lengths[2] : 0;
    if (blur < 0) {
      shadows.push({ inset, unparseable: true, hasGeometry: false, alpha: null });
      continue;
    }
    const geometry = {
      offsetX: lengths[0],
      offsetY: lengths[1],
      blur,
      spread: lengths.length >= 4 ? lengths[3] : 0,
    };
    const colorToken = colorTokens.length === 1 ? colorTokens[0] : null;
    if (colorToken && /^[+-]?(?:\d|\.)/.test(colorToken)) {
      shadows.push({ inset, unparseable: true, hasGeometry: false, alpha: null });
      continue;
    }
    if (colorToken && /^rgba?\(/i.test(colorToken)) {
      const parsedRgb = parseRgba(colorToken);
      if (!parsedRgb) {
        shadows.push({ inset, unparseable: true, hasGeometry: false, alpha: null });
        continue;
      }
      shadows.push({
        inset,
        unparseable: false,
        hasGeometry: true,
        color: parsedRgb,
        alpha: parsedRgb.a,
        ...geometry,
      });
      continue;
    }
    if (colorToken && colorToken.toLowerCase() === 'transparent') {
      shadows.push({
        inset,
        unparseable: false,
        hasGeometry: true,
        color: { r: 0, g: 0, b: 0, a: 0 },
        alpha: 0,
        ...geometry,
      });
      continue;
    }
    const parsedColor = colorToken ? parseRgba(colorToken) : null;
    if (parsedColor) {
      shadows.push({
        inset,
        unparseable: false,
        hasGeometry: true,
        color: parsedColor,
        alpha: parsedColor.a,
        ...geometry,
      });
      continue;
    }
    const modernAlpha = colorToken ? parseModernColorAlpha(colorToken) : null;
    shadows.push({
      inset,
      unparseable: true,
      hasGeometry: true,
      color: null,
      alpha: modernAlpha,
      ...geometry,
    });
  }
  return shadows;
}

const OUTLINE_SIDES = [
  { xSign: -1, ySign: 0 },
  { xSign: 1, ySign: 0 },
  { xSign: 0, ySign: -1 },
  { xSign: 0, ySign: 1 },
];

function evaluateBandSideAtDistance(shadows, surfaceBg, outlineRgba, reachesEdge, blurSampleDistance, side) {
  const collarColors = [];
  const occludingColors = [];
  let interrupted = false;
  let usedBlur = false;
  for (const shadow of shadows) {
    if (shadow.inset) {
      continue;
    }
    if (!shadow.hasGeometry) {
      return { bg: surfaceBg, contrast: 1, obscured: true };
    }
    if (shadow.unparseable) {
      if (shadow.alpha === 0) {
        continue;
      }
      const sideOffset = shadow.offsetX * side.xSign + shadow.offsetY * side.ySign;
      const reach = shadow.blur > 0
        ? shadow.spread + sideOffset + Math.ceil(shadow.blur * 1.5)
        : shadow.spread + sideOffset;
      if (!reachesEdge(reach)) {
        if (!interrupted && (shadow.offsetX !== 0 || shadow.offsetY !== 0)) {
          collarColors.length = 0;
          interrupted = true;
        }
        continue;
      }
      return { bg: surfaceBg, contrast: 1, obscured: true };
    }
    if (shadow.color.a <= 0) {
      continue;
    }
    if (shadow.blur > 0) {
      const sideOffset = shadow.offsetX * side.xSign + shadow.offsetY * side.ySign;
      const sideSpread = shadow.spread + sideOffset;
      // Chromium/Skia expands a CSS blur radius (2 * sigma) by ~3 * sigma = 1.5 * blur.
      const maxBlurReach = sideSpread + Math.ceil(shadow.blur * 1.5);
      if (!reachesEdge(maxBlurReach)) {
        continue;
      }
      if (!interrupted) {
        collarColors.length = 0;
        interrupted = true;
      }
      // 1D infinite half-plane Gaussian CDF upper-bounds the 2D box-shadow blur alpha.
      const sigma = shadow.blur / 2;
      const blurFactor = 0.5 * erfc((blurSampleDistance - sideSpread) / (sigma * Math.SQRT2));
      const effectiveAlpha = shadow.color.a * blurFactor;
      if (effectiveAlpha <= 0) {
        continue;
      }
      usedBlur = true;
      occludingColors.push({
        r: shadow.color.r,
        g: shadow.color.g,
        b: shadow.color.b,
        a: effectiveAlpha,
      });
      if (effectiveAlpha >= 0.999) {
        break;
      }
      continue;
    }
    if (!interrupted && (shadow.offsetX !== 0 || shadow.offsetY !== 0)) {
      collarColors.length = 0;
      interrupted = true;
    }
    const sideOffset = shadow.offsetX * side.xSign + shadow.offsetY * side.ySign;
    const sideReach = shadow.spread + sideOffset;
    if (!reachesEdge(sideReach)) {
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
  let obscured = false;
  if (interrupted && occludingColors.length > 0) {
    const occludingBg = flattenLayers([...occludingColors, surfaceBg]);
    const occludingContrast = ratio(compositeColor(outlineRgba, occludingBg), occludingBg);
    if (occludingContrast != null && (bestContrast == null || occludingContrast < bestContrast)) {
      bestBg = occludingBg;
      bestContrast = occludingContrast;
      obscured = usedBlur;
    }
  }
  return { bg: bestBg, contrast: bestContrast, obscured };
}

function evaluateBandSurface(shadows, surfaceBg, outlineRgba, edge) {
  let bestSide = null;
  for (const side of OUTLINE_SIDES) {
    let worstForSide = null;
    for (const sampleDistance of edge.blurDistances) {
      const candidate = evaluateBandSideAtDistance(
        shadows,
        surfaceBg,
        outlineRgba,
        edge.reaches,
        sampleDistance,
        side
      );
      if (worstForSide == null || (candidate.contrast != null && (worstForSide.contrast == null || candidate.contrast < worstForSide.contrast))) {
        worstForSide = candidate;
      }
    }
    if (worstForSide != null && (bestSide == null || (worstForSide.contrast != null && (bestSide.contrast == null || worstForSide.contrast > bestSide.contrast)))) {
      bestSide = worstForSide;
    }
  }
  return bestSide || { bg: surfaceBg, contrast: null, obscured: false };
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
  // walking shadows front to back in CSS paint order per side so reaching
  // non-zero-alpha unparseable shadows fail closed, known blurred shadows
  // composite with a Gaussian blur upper bound, and earlier offset shadows
  // do not credit later collars.
  const shadows = outlineOffset >= 0 ? parseBoxShadows(style.boxShadow) : [];
  const outerEdge = outlineOffset + outlineWidth;
  const edgeChecks = [
    {
      reaches: (reach) => reach > outerEdge,
      blurDistances: [outerEdge, outerEdge + 0.5, outerEdge + 1],
    },
  ];
  if (outlineOffset > 0) {
    const innerNear = Math.max(0, outlineOffset - 1);
    edgeChecks.push({
      reaches: (reach) => reach >= outlineOffset,
      blurDistances: [innerNear, (innerNear + outlineOffset) / 2, outlineOffset],
    });
  }
  let evaluatedSurfaceBg = surfaceBg;
  let r = null;
  let obscured = false;
  for (const edge of edgeChecks) {
    const band = evaluateBandSurface(shadows, surfaceBg, outlineRgba, edge);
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
