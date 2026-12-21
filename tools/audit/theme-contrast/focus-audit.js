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
    if (tok.toLowerCase() === 'none') {
      return 0;
    }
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
  if (alphaTok.toLowerCase() === 'none') {
    return 0;
  }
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

// Rotate into side coordinates. The outward normal starts at the border,
// and the tangent starts at the midpoint of the side. Missing dimensions
// leave an unbounded box for callers without browser measurements.
function getShadowCoverage(shadow, side, edge, distance) {
  const { offsetX, offsetY, spread, blur } = shadow;
  const normal = offsetX * side.xSign + offsetY * side.ySign;
  const tangent = (side.xSign ? offsetY : offsetX) - (blur === 0 ? 0 : (side.tangentOffset || 0));
  const start = normal - side.depth - spread;
  const end = normal + spread;
  const halfSpan = side.length / 2 + spread;
  const support = Math.ceil(1.5 * blur);
  if (start >= end || halfSpan <= 0) {
    return 0;
  }
  if (!side.projective && (!edge.reaches(end + support) || start - support >= edge.far)) {
    return 0;
  }
  if (blur === 0) {
    if (distance < start || distance > end) {
      return 0;
    }
    if (side.projective) {
      return 1;
    }
    // Intersect the shadow with this device pixel along the tangent.
    // Keep the two pixels separate so opposite edges composite in paint order.
    const lo = Math.max(side.pixelStart, (tangent - halfSpan) * side.tangentScale);
    const hi = Math.min(side.pixelStart + 1, (tangent + halfSpan) * side.tangentScale);
    return Math.max(0, hi - lo);
  }
  if (!side.projective && Math.abs(tangent) > halfSpan + support) {
    return 0;
  }
  if (shadow.unparseable || side.projective) {
    return 1;
  }
  // Integrate the separable Gaussian over both finite axes of the box.
  // A blur no wider than one device pixel is sampled at the pixel center.
  const scale = (blur / 2) * Math.SQRT2;
  const sample = blur <= 1 ? edge.mid : distance;
  const mass = (lo, hi) => 0.5 * (erfc(lo / scale) - erfc(hi / scale));
  const coverage = mass(start - sample, end - sample) * mass(tangent - halfSpan, tangent + halfSpan);
  return Math.min(1, Math.max(0, coverage));
}

function luminanceGradient(color) {
  const deriv = (v) => {
    const c = v / 255;
    if (c <= 0.04045) {
      return 1 / (12.92 * 255);
    }
    return (2.4 / (1.055 * 255)) * (((c + 0.055) / 1.055) ** 1.4);
  };
  return {
    r: 0.2126 * deriv(color.r),
    g: 0.7152 * deriv(color.g),
    b: 0.0722 * deriv(color.b),
  };
}

function minSegmentLuminance(a, b) {
  const phi = (Math.sqrt(5) - 1) / 2;
  const blend = (t) => ({
    r: a.r + (b.r - a.r) * t,
    g: a.g + (b.g - a.g) * t,
    b: a.b + (b.b - a.b) * t,
    a: 1,
  });
  let lo = 0;
  let hi = 1;
  let t1 = hi - phi * (hi - lo);
  let t2 = lo + phi * (hi - lo);
  let l1 = luminance(blend(t1));
  let l2 = luminance(blend(t2));
  for (let i = 0; i < 40; i++) {
    if (l1 < l2) {
      hi = t2;
      t2 = t1;
      l2 = l1;
      t1 = hi - phi * (hi - lo);
      l1 = luminance(blend(t1));
    } else {
      lo = t1;
      t1 = t2;
      l1 = l2;
      t2 = lo + phi * (hi - lo);
      l2 = luminance(blend(t2));
    }
  }
  const mid = (lo + hi) / 2;
  const candidates = [a, b, blend(mid)];
  let bestColor = candidates[0];
  let bestLum = luminance(bestColor);
  for (let i = 1; i < candidates.length; i++) {
    const candidateLum = luminance(candidates[i]);
    if (candidateLum < bestLum) {
      bestLum = candidateLum;
      bestColor = candidates[i];
    }
  }
  return { color: bestColor, lum: bestLum };
}

function minPolytopeLuminance(vertices) {
  if (vertices.length === 1) {
    return luminance(vertices[0]);
  }
  let current = vertices[0];
  let currentLum = luminance(current);
  for (let i = 1; i < vertices.length; i++) {
    const vLum = luminance(vertices[i]);
    if (vLum < currentLum) {
      current = vertices[i];
      currentLum = vLum;
    }
  }
  let lower = 0;
  for (let iter = 0; iter < 24; iter++) {
    const grad = luminanceGradient(current);
    let target = vertices[0];
    let bestDot = grad.r * target.r + grad.g * target.g + grad.b * target.b;
    for (let i = 1; i < vertices.length; i++) {
      const v = vertices[i];
      const dot = grad.r * v.r + grad.g * v.g + grad.b * v.b;
      if (dot < bestDot) {
        bestDot = dot;
        target = v;
      }
    }
    // A feasible iterate is an upper bound. Minimize its supporting
    // plane over the vertices to certify a lower bound even at the cap.
    const gap = grad.r * current.r + grad.g * current.g + grad.b * current.b - bestDot;
    lower = Math.max(lower, currentLum - gap);
    if (gap < 1e-9) {
      break;
    }
    const step = minSegmentLuminance(current, target);
    current = step.color;
    currentLum = step.lum;
  }
  // The rounded sRGB breakpoint has a jump of 2.33e-9 in linear light.
  return Math.max(0, lower - 3e-9);
}

// Unknown dimensions or very wide device blurs leave a range of opacities.
// Preserve each layer's shared scalar opacity across RGB channels by tracking
// reachable composite vertices back to front and bounding the convex relative
// luminance over their blend segment or convex hull.
function getBoundedContrast(layers, surfaceBg, outline) {
  const base = typeof surfaceBg === 'string' ? parseRgba(surfaceBg) : surfaceBg;
  if (!base) {
    return 1;
  }
  const backToFront = layers.slice().reverse();
  let boundedCount = 0;
  for (const layer of backToFront) {
    if (layer.bounded) {
      boundedCount += 1;
    }
  }
  if (boundedCount <= 4) {
    let vertices = [{ r: base.r, g: base.g, b: base.b, a: 1 }];
    for (const layer of backToFront) {
      if (layer.bounded) {
        const next = [];
        for (const v of vertices) {
          next.push(v);
          next.push(compositeColor(layer, v));
        }
        vertices = next;
      } else {
        vertices = vertices.map((v) => compositeColor(layer, v));
      }
    }
    const minBgLum = minPolytopeLuminance(vertices);
    let maxBgLum = luminance(vertices[0]);
    for (let i = 1; i < vertices.length; i++) {
      const vLum = luminance(vertices[i]);
      if (vLum > maxBgLum) {
        maxBgLum = vLum;
      }
    }
    const inkVertices = outline.a === 1
      ? [{ r: outline.r, g: outline.g, b: outline.b, a: 1 }]
      : vertices.map((v) => compositeColor(outline, v));
    const minInkLum = minPolytopeLuminance(inkVertices);
    let maxInkLum = luminance(inkVertices[0]);
    for (let i = 1; i < inkVertices.length; i++) {
      const vLum = luminance(inkVertices[i]);
      if (vLum > maxInkLum) {
        maxInkLum = vLum;
      }
    }
    // Allow for the same sRGB breakpoint when bounding vertex maxima.
    maxBgLum += 3e-9;
    maxInkLum += 3e-9;
    if (minInkLum > maxBgLum) {
      return (minInkLum + 0.05) / (maxBgLum + 0.05);
    }
    if (maxInkLum < minBgLum) {
      return (minBgLum + 0.05) / (maxInkLum + 0.05);
    }
    return 1;
  }
  let low = base;
  let high = base;
  for (const layer of backToFront) {
    const darker = compositeColor(layer, low);
    const lighter = compositeColor(layer, high);
    if (layer.bounded) {
      for (const channel of ['r', 'g', 'b']) {
        darker[channel] = Math.min(low[channel], darker[channel]);
        lighter[channel] = Math.max(high[channel], lighter[channel]);
      }
    }
    low = darker;
    high = lighter;
  }
  const inkLow = compositeColor(outline, low);
  const inkHigh = compositeColor(outline, high);
  if (luminance(inkLow) > luminance(high)) {
    return ratio(inkLow, high);
  }
  if (luminance(inkHigh) < luminance(low)) {
    return ratio(inkHigh, low);
  }
  return 1;
}

function evaluateBandSideAtDistance(shadows, surfaceBg, outlineRgba, edge, distance, side) {
  const layers = [];
  const measured = Number.isFinite(side.depth) && Number.isFinite(side.length);
  let interrupted = false;
  let usedBlur = false;
  for (const shadow of shadows) {
    if (shadow.inset || shadow.alpha === 0) {
      continue;
    }
    if (!shadow.hasGeometry) {
      return { bg: surfaceBg, contrast: 1, obscured: true };
    }
    const offset = shadow.offsetX !== 0 || shadow.offsetY !== 0;
    const coverage = getShadowCoverage(shadow, side, edge, distance);
    if (coverage <= 0) {
      // With no measured box an offset layer may still interrupt a collar.
      if (!measured && offset && !shadow.blur) {
        interrupted = true;
      }
      continue;
    }
    if (shadow.unparseable) {
      return { bg: surfaceBg, contrast: 1, obscured: true };
    }
    // Beyond 128 device pixels of sigma Chrome can paint a much denser
    // blur. Bound the entire opacity range instead of assuming CSS sigma.
    // Non-affine projective transforms also fall back conservatively.
    const wide = shadow.blur > 0 && (side.projective || shadow.blur * side.scale > 256);
    const bounded = wide || (!measured && shadow.blur > 0);
    interrupted ||= offset || bounded;
    usedBlur ||= shadow.blur > 0;
    const a = wide ? shadow.alpha : shadow.alpha * coverage;
    layers.push({ ...shadow.color, a, bounded });
    if (!bounded && a === 1) {
      break;
    }
  }
  const bg = layers.length ? flattenLayers([...layers, surfaceBg]) : surfaceBg;
  const contrast = ratio(compositeColor(outlineRgba, bg), bg);
  if (interrupted) {
    const plain = ratio(compositeColor(outlineRgba, surfaceBg), surfaceBg);
    if (layers.some((layer) => layer.bounded)) {
      const bound = getBoundedContrast(layers, surfaceBg, outlineRgba);
      if (bound < Math.min(plain, contrast)) {
        return { bg: surfaceBg, contrast: bound, obscured: true };
      }
    }
    if (plain <= contrast) {
      return { bg: surfaceBg, contrast: plain, obscured: false };
    }
  }
  return { bg, contrast, obscured: usedBlur };
}

function getSideSampleCenters(shadows, side, edge) {
  const measured = Number.isFinite(side.depth) && Number.isFinite(side.length);
  if (!measured || side.projective || !(side.tangentScale > 0) || !Number.isFinite(side.tangentScale)) {
    return [0];
  }
  const halfSide = (side.length / 2) * side.tangentScale;
  const points = [-halfSide, halfSide];
  for (const shadow of shadows) {
    if (shadow.inset || shadow.alpha === 0 || !shadow.hasGeometry || shadow.blur !== 0) {
      continue;
    }
    const normal = shadow.offsetX * side.xSign + shadow.offsetY * side.ySign;
    const tangent = side.xSign ? shadow.offsetY : shadow.offsetX;
    const start = normal - side.depth - shadow.spread;
    const end = normal + shadow.spread;
    const halfSpan = side.length / 2 + shadow.spread;
    if (start >= end || halfSpan <= 0 || !edge.reaches(end) || start >= edge.far) {
      continue;
    }
    const lo = (tangent - halfSpan) * side.tangentScale;
    const hi = (tangent + halfSpan) * side.tangentScale;
    if (hi <= -halfSide || lo >= halfSide) {
      continue;
    }
    if (lo > -halfSide && lo < halfSide) {
      points.push(lo);
    }
    if (hi > -halfSide && hi < halfSide) {
      points.push(hi);
    }
  }
  points.sort((a, b) => a - b);
  const centers = [];
  let prev = points[0];
  for (let i = 1; i < points.length; i++) {
    const next = points[i];
    if (next - prev > 1e-12) {
      centers.push((prev + next) / 2);
      prev = next;
    }
  }
  return centers.length > 0 ? centers : [0];
}

function evaluateBandSurface(shadows, surfaceBg, outlineRgba, edge, {
  width = Infinity, height = Infinity, scaleX = 1, scaleY = 1, projective = false,
}) {
  let bestSide = null;
  for (const direction of OUTLINE_SIDES) {
    const side = {
      ...direction,
      scale: Math.max(scaleX, scaleY),
      tangentScale: direction.xSign ? scaleY : scaleX,
      depth: direction.xSign ? width : height,
      length: direction.xSign ? height : width,
      projective,
    };
    let bestForSide = null;
    for (const center of getSideSampleCenters(shadows, side, edge)) {
      const tangentOffset = side.tangentScale > 0 && Number.isFinite(side.tangentScale)
        ? center / side.tangentScale
        : 0;
      let worstForSample = null;
      for (const pixelStart of [center - 1, center]) {
        for (const sampleDistance of [edge.near, edge.mid, edge.far]) {
          const candidate = evaluateBandSideAtDistance(
            shadows,
            surfaceBg,
            outlineRgba,
            edge,
            sampleDistance,
            { ...side, pixelStart, tangentOffset }
          );
          if (worstForSample == null || (candidate.contrast != null && (worstForSample.contrast == null || candidate.contrast < worstForSample.contrast))) {
            worstForSample = candidate;
          }
        }
      }
      if (worstForSample != null && (bestForSide == null || (worstForSample.contrast != null && (bestForSide.contrast == null || worstForSample.contrast > bestForSide.contrast)))) {
        bestForSide = worstForSample;
      }
    }
    if (bestForSide != null && (bestSide == null || (bestForSide.contrast != null && (bestSide.contrast == null || bestForSide.contrast > bestSide.contrast)))) {
      bestSide = bestForSide;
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
  // composite over the measured box, and earlier offset shadows
  // do not credit later collars.
  const shadows = outlineOffset >= 0 ? parseBoxShadows(style.boxShadow) : [];
  const outerEdge = outlineOffset + outlineWidth;
  const edgeChecks = [
    {
      reaches: (reach) => reach > outerEdge,
      near: outerEdge, mid: outerEdge + 0.5, far: outerEdge + 1,
    },
  ];
  if (outlineOffset > 0) {
    const innerNear = Math.max(0, outlineOffset - 1);
    edgeChecks.push({
      reaches: (reach) => reach >= outlineOffset,
      near: innerNear, mid: (innerNear + outlineOffset) / 2, far: outlineOffset,
    });
  }
  let evaluatedSurfaceBg = surfaceBg;
  let r = null;
  let obscured = false;
  for (const edge of edgeChecks) {
    const band = evaluateBandSurface(shadows, surfaceBg, outlineRgba, edge, style);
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
                const rect = el.getBoundingClientRect();
                const s = getComputedStyle(el);
                // Outer SVG has a CSS viewport but no HTML offsets. Its
                // getBBox() describes the artwork, not the focus box.
                const svg = el.tagName.toLowerCase() === 'svg';
                const w = svg ? parseFloat(s.width) : el.offsetWidth;
                const h = svg ? parseFloat(s.height) : el.offsetHeight;
                const hasOffsetBox = Number.isFinite(w) && w > 0 && Number.isFinite(h)
                  && (h > 0 || (h === 0 && s.display === 'inline'));
                const width = hasOffsetBox ? w : rect.width;
                const height = hasOffsetBox ? h : rect.height;
                // A rotated bounding rectangle can grow without any scale.
                // Compose CSS Transforms Level 2 properties (translate, rotate,
                // scale, transform) and parent perspective into a 4x4 matrix.
                const pixels = (el.currentCSSZoom || 1) * (globalThis.devicePixelRatio || 1);
                const identity = [
                  1, 0, 0, 0,
                  0, 1, 0, 0,
                  0, 0, 1, 0,
                  0, 0, 0, 1,
                ];
                const mul4 = (a, b) => {
                  const out = new Array(16);
                  for (let r = 0; r < 4; r++) {
                    for (let c = 0; c < 4; c++) {
                      out[r * 4 + c] = a[r * 4] * b[c]
                        + a[r * 4 + 1] * b[4 + c]
                        + a[r * 4 + 2] * b[8 + c]
                        + a[r * 4 + 3] * b[12 + c];
                    }
                  }
                  return out;
                };
                const parseScaleFactor = (tok) => {
                  const val = parseFloat(tok);
                  return tok.endsWith('%') ? val / 100 : val;
                };
                const parseAngleRad = (tok) => {
                  const val = parseFloat(tok);
                  if (tok.endsWith('grad')) {
                    return (val * Math.PI) / 200;
                  }
                  if (tok.endsWith('rad')) {
                    return val;
                  }
                  if (tok.endsWith('turn')) {
                    return val * 2 * Math.PI;
                  }
                  return (val * Math.PI) / 180;
                };
                const rotate4 = (value) => {
                  const parts = value.trim().split(/\s+/);
                  let ax = 0;
                  let ay = 0;
                  let az = 1;
                  let angleTok = parts[0];
                  if (parts.length === 2) {
                    ax = parts[0] === 'x' ? 1 : 0;
                    ay = parts[0] === 'y' ? 1 : 0;
                    az = parts[0] === 'z' ? 1 : 0;
                    angleTok = parts[1];
                  } else if (parts.length === 4) {
                    ax = Number(parts[0]);
                    ay = Number(parts[1]);
                    az = Number(parts[2]);
                    angleTok = parts[3];
                  } else if (parts.length !== 1) {
                    return null;
                  }
                  const len = Math.hypot(ax, ay, az);
                  const angle = parseAngleRad(angleTok);
                  if (!Number.isFinite(len) || !Number.isFinite(angle)) {
                    return null;
                  }
                  if (len === 0 || angle === 0) {
                    return identity;
                  }
                  const x = ax / len;
                  const y = ay / len;
                  const z = az / len;
                  const c = Math.cos(angle);
                  const sn = Math.sin(angle);
                  const t = 1 - c;
                  return [
                    t * x * x + c, t * x * y - z * sn, t * x * z + y * sn, 0,
                    t * x * y + z * sn, t * y * y + c, t * y * z - x * sn, 0,
                    t * x * z - y * sn, t * y * z + x * sn, t * z * z + c, 0,
                    0, 0, 0, 1,
                  ];
                };
                const domMatrix4 = (text) => {
                  const m = new DOMMatrixReadOnly(text);
                  if (typeof m.m11 === 'number') {
                    return [
                      m.m11, m.m21, m.m31, m.m41,
                      m.m12, m.m22, m.m32, m.m42,
                      m.m13, m.m23, m.m33, m.m43,
                      m.m14, m.m24, m.m34, m.m44,
                    ];
                  }
                  return [
                    m.a, m.c, 0, m.e || 0,
                    m.b, m.d, 0, m.f || 0,
                    0, 0, 1, 0,
                    0, 0, 0, 1,
                  ];
                };
                const parseOriginZ = (value) => {
                  const parts = value.trim().split(/\s+/);
                  if (parts.length < 2 || parts.length > 3) {
                    return NaN;
                  }
                  if (parts.length === 2) {
                    return 0;
                  }
                  const zTok = parts[2];
                  if (zTok !== '0' && !zTok.endsWith('px')) {
                    return NaN;
                  }
                  return parseFloat(zTok);
                };
                const forcesFlattening = (css) => {
                  if (css.transformStyle !== 'preserve-3d') {
                    return true;
                  }
                  if (css.opacity && parseFloat(css.opacity) < 1) {
                    return true;
                  }
                  if (css.isolation === 'isolate') {
                    return true;
                  }
                  if (css.mixBlendMode && css.mixBlendMode !== 'normal') {
                    return true;
                  }
                  if (css.filter && css.filter !== 'none') {
                    return true;
                  }
                  if (css.backdropFilter && css.backdropFilter !== 'none') {
                    return true;
                  }
                  if (css.clipPath && css.clipPath !== 'none') {
                    return true;
                  }
                  if (css.clip && css.clip !== 'auto'
                      && (css.position === 'absolute' || css.position === 'fixed')) {
                    return true;
                  }
                  if ((css.maskImage && css.maskImage !== 'none')
                      || (css.webkitMaskImage && css.webkitMaskImage !== 'none')
                      || (css.webkitMaskBoxImageSource && css.webkitMaskBoxImageSource !== 'none')) {
                    return true;
                  }
                  if ((css.overflowX && css.overflowX !== 'visible')
                      || (css.overflowY && css.overflowY !== 'visible')
                      || (css.overflow && css.overflow !== 'visible')) {
                    return true;
                  }
                  if (css.viewTransitionName && css.viewTransitionName !== 'none') {
                    return true;
                  }
                  if (css.willChange && css.willChange !== 'auto') {
                    for (const token of css.willChange.split(/[\s,]+/)) {
                      if (token === 'opacity' || token === 'filter' || token === 'backdrop-filter') {
                        return true;
                      }
                    }
                  }
                  return false;
                };
                const localMatrix = (css) => {
                  let local = identity;
                  let hasTransform = false;
                  if (css.translate && css.translate !== 'none') {
                    const parts = css.translate.trim().split(/\s+/);
                    const tx = parts[0] && parts[0].endsWith('px') ? parseFloat(parts[0]) : 0;
                    const ty = parts[1] && parts[1].endsWith('px') ? parseFloat(parts[1]) : 0;
                    const tz = parts[2] ? parseFloat(parts[2]) : 0;
                    if (!Number.isFinite(tz)) {
                      return null;
                    }
                    local = mul4(local, [
                      1, 0, 0, tx,
                      0, 1, 0, ty,
                      0, 0, 1, tz,
                      0, 0, 0, 1,
                    ]);
                    hasTransform = true;
                  }
                  if (css.rotate && css.rotate !== 'none') {
                    const r = rotate4(css.rotate);
                    if (!r) {
                      return null;
                    }
                    local = mul4(local, r);
                    hasTransform = true;
                  }
                  if (css.scale && css.scale !== 'none') {
                    const parts = css.scale.trim().split(/\s+/).map(parseScaleFactor);
                    const sx = parts[0];
                    const sy = parts.length >= 2 ? parts[1] : sx;
                    const sz = parts.length >= 3 ? parts[2] : 1;
                    if (!Number.isFinite(sx) || !Number.isFinite(sy) || !Number.isFinite(sz)) {
                      return null;
                    }
                    local = mul4(local, [
                      sx, 0, 0, 0,
                      0, sy, 0, 0,
                      0, 0, sz, 0,
                      0, 0, 0, 1,
                    ]);
                    hasTransform = true;
                  }
                  if (css.transform && css.transform !== 'none') {
                    local = mul4(local, domMatrix4(css.transform));
                    hasTransform = true;
                  }
                  if (hasTransform && css.transformOrigin) {
                    const oz = parseOriginZ(css.transformOrigin);
                    if (!Number.isFinite(oz)) {
                      return null;
                    }
                    local = mul4([
                      1, 0, 0, 0,
                      0, 1, 0, 0,
                      0, 0, 1, oz,
                      0, 0, 0, 1,
                    ], mul4(local, [
                      1, 0, 0, 0,
                      0, 1, 0, 0,
                      0, 0, 1, -oz,
                      0, 0, 0, 1,
                    ]));
                  }
                  return local;
                };
                // Boxless display: contents ancestors do not apply local
                // transforms, perspective, transform-style, or grouping styles.
                const nextBoxAncestor = (start) => {
                  for (let candidate = start; candidate; candidate = candidate.parentElement) {
                    const candidateCss = getComputedStyle(candidate);
                    if (candidateCss.display !== 'contents') {
                      return { node: candidate, css: candidateCss };
                    }
                  }
                  return null;
                };
                let matrix = identity;
                let projective = false;
                let hasTiltZ = false;
                let node = el;
                let css = s;
                while (node) {
                  const local = localMatrix(css);
                  if (!local) {
                    projective = true;
                    break;
                  }
                  const nodeZoom = node.currentCSSZoom || 1;
                  // Conjugate the full local 4x4 matrix by diag(z, z, z, 1) so
                  // every composed translation and perspective term shares one
                  // layout-pixel coordinate system (tx/ty/tz * z, px/py/pz / z).
                  const zoomedLocal = [
                    local[0], local[1], local[2], local[3] * nodeZoom,
                    local[4], local[5], local[6], local[7] * nodeZoom,
                    local[8], local[9], local[10], local[11] * nodeZoom,
                    local[12] / nodeZoom, local[13] / nodeZoom, local[14] / nodeZoom, local[15],
                  ];
                  if (Math.abs(zoomedLocal[12]) > 1e-9 || Math.abs(zoomedLocal[13]) > 1e-9) {
                    projective = true;
                    break;
                  }
                  if (Math.abs(zoomedLocal[8]) > 1e-9 || Math.abs(zoomedLocal[9]) > 1e-9) {
                    hasTiltZ = true;
                  }
                  matrix = mul4(zoomedLocal, matrix);
                  const next = nextBoxAncestor(node.parentElement);
                  if (next) {
                    if (next.css.perspective && next.css.perspective !== 'none') {
                      const dist = parseFloat(next.css.perspective);
                      if (!hasTiltZ && Number.isFinite(dist) && dist >= 0) {
                        // CSS Transforms L2 clamps perspective distances below 1px to 1px
                        // in zoomed layout pixels.
                        const nextZoom = next.node.currentCSSZoom || 1;
                        const clampedDist = Math.max(1, dist * nextZoom);
                        matrix = mul4([
                          1, 0, 0, 0,
                          0, 1, 0, 0,
                          0, 0, 1, 0,
                          0, 0, -1 / clampedDist, 1,
                        ], matrix);
                      } else {
                        projective = true;
                        break;
                      }
                    }
                    if (forcesFlattening(next.css)) {
                      if (Math.abs(matrix[12]) > 1e-9 || Math.abs(matrix[13]) > 1e-9 || matrix[15] <= 1e-6) {
                        projective = true;
                        break;
                      }
                      const invW = 1 / matrix[15];
                      matrix = [
                        matrix[0] * invW, matrix[1] * invW, 0, matrix[3] * invW,
                        matrix[4] * invW, matrix[5] * invW, 0, matrix[7] * invW,
                        0, 0, 1, 0,
                        0, 0, 0, 1,
                      ];
                      hasTiltZ = false;
                    }
                  }
                  node = next ? next.node : null;
                  css = next ? next.css : null;
                }
                if (!projective && (Math.abs(matrix[12]) > 1e-9 || Math.abs(matrix[13]) > 1e-9 || matrix[15] <= 1e-6)) {
                  projective = true;
                }
                let scaleX = pixels;
                let scaleY = pixels;
                if (!projective) {
                  const invW = pixels / matrix[15];
                  scaleX = Math.hypot(matrix[0] * invW, matrix[4] * invW);
                  scaleY = Math.hypot(matrix[1] * invW, matrix[5] * invW);
                  if (!Number.isFinite(scaleX) || !Number.isFinite(scaleY)) {
                    projective = true;
                    scaleX = pixels;
                    scaleY = pixels;
                  }
                }
                const collector = (typeof window !== 'undefined' && window.__aa2FocusAuditHelpers)
                  ? window.__aa2FocusAuditHelpers.collectBackgroundLayers
                  : collectBackgroundLayers;
                const outlineOffsetValue = parseFloat(s.outlineOffset) || 0;
                const ownLayers = collector(el, getComputedStyle, { includeSelf: true });
                const surfaceLayers = collector(el, getComputedStyle, { includeSelf: outlineOffsetValue < 0 });
                return {
                  width,
                  height,
                  scaleX,
                  scaleY,
                  projective,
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
              // Keep the public finding format independent of sampling geometry.
              const { width, height, scaleX, scaleY, projective, ...reportedStyle } = style;
              const finding = {
                theme,
                tab,
                control: controls[i],
                reason: evaluation.reason,
                style: { ...reportedStyle, surfaceBg: evaluation.surfaceBg },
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
