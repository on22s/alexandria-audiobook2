"""Rendered browser contracts for UI theme layout, switching, and WCAG contrast fixes.

Covers:
- #3523: Audio Editor speaker <select> width at 1280 px and #voices-keep-in-library
  staying square at 390 px across all 8 themes.
- #3522: Switching away from `leek` (and across all 8 themes) with closed <details>
  updates the five #setup-tab LLM provider fields immediately with no stale colours.
- #3521: All five pre-existing WCAG AA / non-text UI contrast surfaces across the
  six existing themes (#sys-gpu-val, .navbar-brand focus ring, .report-list-item:hover,
  #advancedNavDropdown focus ring in night, light Use candidate button, and cyberpunk
  voice.seed_apply alert button).
- #3524: PC-98 Light #voices-tab header disclosure buttons paint with standard
  button faces rather than navy selection colours.
- #4023, #4022, #4006: warning, info and primary badges, the batch-review totals
  box and every .btn-outline-dark link meet WCAG AA across all 8 themes.
- #4459: casting tag labels and remove buttons reach 4.5:1 in all 8 themes.
- Light and both PC-98 themes: focus rings, status inks, unticked boxes, status icons,
  and read-only and disabled controls stay visible on cards, title bars and the navbar.
- #4568: Cyberpunk, Bread and Leek draw a visible focus ring on the same controls.
- #4592: PC-98 rings on the menu bar and the skip link reach 3:1, and every alert kind in Cyberpunk is dark.
- #4010: Dataset Builder buttons keep whole words at 390 px and stay on one row at 1280 px.
"""
import html
import json
from pathlib import Path
import re
import subprocess
import tempfile
import unittest

from tests.test_dropdown_layers import EXPECTED_THEMES, find_browser
from tests.test_table_themes import extract_function
from tests.frontend_source import build_frontend_js_dir

STATIC = Path(__file__).resolve().parents[1] / "static"


def _get_dataset_buttons_js():
    """JavaScript that shows the Dataset Builder and measures its buttons in the shortest and longest languages."""
    labels = {}
    for locale in ("en", "es-419"):
        catalog = json.loads((STATIC / f"i18n/ui.{locale}.json").read_text(encoding="utf-8"))
        messages = catalog.get("messages", catalog)
        labels[locale] = {key: text for key, text in messages.items() if key.startswith("dataset.")}
    return "const datasetLabels = " + json.dumps(labels).replace("</", "<\\/") + r""";
    const getDatasetButtons = () => {
        const tab = document.getElementById('dataset-builder-tab');
        const form = document.getElementById('dsb-form-area');
        const tabs = Array.from(document.querySelectorAll('.tab-content'));
        const shown = [form, document.getElementById('dsb-btn-delete-project'), document.getElementById('dsb-btn-cancel')];
        const before = [...tabs, ...shown].map((el) => el.style.display);
        tabs.forEach((el) => { el.style.display = el === tab ? 'block' : 'none'; });
        shown.forEach((el) => { el.style.display = ''; });
        const result = {};
        for (const [locale, labels] of Object.entries(datasetLabels)) {
            tab.querySelectorAll('[data-i18n^="dataset."]').forEach((el) => { el.textContent = labels[el.dataset.i18n]; });
            const buttons = Array.from(tab.querySelectorAll('button')).filter((el) => el.getClientRects().length).map((el) => {
                const text = el.querySelector('span').firstChild;
                const splitWords = Array.from(text.data.matchAll(/\S+/g)).filter((word) => {
                    const range = document.createRange();
                    range.setStart(text, word.index);
                    range.setEnd(text, word.index + word[0].length);
                    return new Set(Array.from(range.getClientRects(), (rect) => Math.round(rect.top))).size > 1;
                }).map((word) => word[0]);
                const rect = el.getBoundingClientRect();
                return { label: text.data, splitWords, top: Math.round(rect.top), height: rect.height, right: rect.right };
            });
            result[locale] = { buttons, formRight: form.getBoundingClientRect().right, windowWidth: window.innerWidth,
                visibleWidth: document.documentElement.clientWidth, pageWidth: document.documentElement.scrollWidth };
        }
        tab.querySelectorAll('[data-i18n^="dataset."]').forEach((el) => { el.textContent = datasetLabels.en[el.dataset.i18n]; });
        [...tabs, ...shown].forEach((el, index) => { el.style.display = before[index]; });
        return result;
    };"""


def _inline_stylesheets(source):
    """Inline local <link rel=stylesheet> tags so headless Chrome exposes cssRules."""
    def repl(match):
        tag = match.group(0)
        if "stylesheet" not in tag.lower():
            return tag
        href = re.search(r'href=["\'](/static/[^"\'?]+)', tag)
        if not href:
            return ""
        rel = href.group(1)[len("/static/"):]
        css_path = STATIC / rel
        if not css_path.is_file():
            return ""
        return "<style>" + css_path.read_text(encoding="utf-8") + "</style>"
    return re.sub(r"<link\b[^>]*>", repl, source, flags=re.I)


def _load_rendered_fixture():
    source = (STATIC / "index.html").read_text(encoding="utf-8")
    source = re.sub(r"<script\b[^>]*>.*?</script>", "", source, flags=re.S | re.I)
    source = _inline_stylesheets(source)
    source = source.replace("/static/", STATIC.as_uri() + "/")
    core = ((build_frontend_js_dir() / 'app-core.js')).read_text(encoding="utf-8")
    theme_list = re.search(r"const THEMES = \[[\s\S]*?\];", core)
    if not theme_list:
        raise RuntimeError("Could not extract THEMES from app-core.js")
    i18n = (STATIC / "js/app-i18n.js").read_text(encoding="utf-8")
    casting = (STATIC / "js/app-casting-research.js").read_text(encoding="utf-8")
    theme_js = theme_list.group(0) + "\n" + "\n".join(
        extract_function(core, name)
        for name in ("applyTheme", "getThemeLabel", "renderThemeControl")
    )
    probe = r"""
(() => {
    const parseRgba = (color) => {
        const match = String(color || '').match(/rgba?\(([^)]+)\)/);
        if (!match) {
            return null;
        }
        const parts = match[1].split(/[,\s/]+/).filter(Boolean).map(Number);
        if (parts.length < 3 || parts.slice(0, 3).some(Number.isNaN)) {
            return null;
        }
        return [parts[0], parts[1], parts[2], parts.length > 3 && !Number.isNaN(parts[3]) ? parts[3] : 1];
    };
    const composite = (fg, bg) => {
        const a = fg[3];
        return [
            fg[0] * a + bg[0] * (1 - a),
            fg[1] * a + bg[1] * (1 - a),
            fg[2] * a + bg[2] * (1 - a),
            1,
        ];
    };
    const effectiveBg = (el) => {
        const layers = [];
        let node = el;
        while (node && node.nodeType === 1) {
            const rgba = parseRgba(getComputedStyle(node).backgroundColor);
            if (rgba && rgba[3] > 0) {
                layers.push(rgba);
                if (rgba[3] >= 0.999) {
                    break;
                }
            }
            node = node.parentElement;
        }
        let acc = [255, 255, 255, 1];
        for (let i = layers.length - 1; i >= 0; i--) {
            acc = composite(layers[i], acc);
        }
        return acc;
    };
    const lum = (rgba) => {
        const ch = rgba.slice(0, 3).map((v) => {
            const s = v / 255;
            return s <= 0.04045 ? s / 12.92 : ((s + 0.055) / 1.055) ** 2.4;
        });
        return 0.2126 * ch[0] + 0.7152 * ch[1] + 0.0722 * ch[2];
    };
    const contrast = (c1, c2) => {
        const l1 = lum(c1);
        const l2 = lum(c2);
        return (Math.max(l1, l2) + 0.05) / (Math.min(l1, l2) + 0.05);
    };
    const resolveVar = (prop) => {
        const probe = document.createElement('span');
        probe.style.cssText = 'position:fixed;width:0;height:0;visibility:hidden;';
        probe.style.color = `var(${prop})`;
        document.body.appendChild(probe);
        const val = getComputedStyle(probe).color;
        probe.remove();
        return val;
    };
    const out = { switch3522: {}, layout3523: {}, contrast3521: {}, voices3524: {} };
    const existingThemes = ['light', 'night', 'super-night', 'cyberpunk', 'bread', 'leek'];
    const allThemes = THEMES.map((t) => t.key);
    const llmIds = [
        'llm-provider-headers',
        'llm-transport',
        'llm-on-this-gpu',
        'llm-reasoning-effort',
        'llm-provider-extra-body',
    ];

    // #3522: ensure closed <details> LLM fields (and nested descendants) match target tokens immediately on switch.
    const details = document.getElementById('llm-transport').closest('details');
    details.open = false;
    const nestedWrap = document.createElement('div');
    nestedWrap.innerHTML = '<input id="probe-nested-details-input" type="text" class="form-control">';
    details.appendChild(nestedWrap);
    const allSwitchIds = [...llmIds, 'probe-nested-details-input'];
    const expectedByTheme = {};
    for (const theme of allThemes) {
        applyTheme(theme, false);
        expectedByTheme[theme] = {
            color: resolveVar('--text-primary'),
            bg: resolveVar('--bg-input'),
            border: resolveVar('--border-input'),
        };
    }
    for (const target of allThemes) {
        applyTheme('light', false);
        applyTheme('leek', false);
        applyTheme(target, false);
        const fields = {};
        for (const id of allSwitchIds) {
            const el = document.getElementById(id);
            const cs = getComputedStyle(el);
            fields[id] = {
                color: cs.color,
                bg: cs.backgroundColor,
                border: cs.borderTopColor,
            };
        }
        details.open = true;
        const afterOpen = {};
        for (const id of allSwitchIds) {
            const el = document.getElementById(id);
            const cs = getComputedStyle(el);
            afterOpen[id] = {
                color: cs.color,
                bg: cs.backgroundColor,
                border: cs.borderTopColor,
            };
        }
        details.open = false;
        out.switch3522[target] = { expected: expectedByTheme[target], fields, afterOpen };
    }
    nestedWrap.remove();

    // #3523 (1280 px): Audio Editor speaker <select> width with medium speaker names.
    document.querySelectorAll('.tab-content').forEach((tab) => {
        tab.style.display = tab.id === 'editor-tab' ? 'block' : 'none';
    });
    const tbody = document.querySelector('.editor-review-main table tbody');
    tbody.className = 'chunk-batch';
    tbody.style.setProperty('--lines', '3');
    const sampleNames = ['Narrator', 'Captain Vane', 'UNKNOWN'];
    tbody.innerHTML = sampleNames.map((name, i) => `
        <tr class="chunk-row">
            <td></td>
            <td><select class="form-select form-select-sm" data-voice-roster="speaker"><option selected>${name}</option></select></td>
            <td><textarea class="form-control form-control-sm">Line ${i + 1}</textarea></td>
            <td><textarea class="form-control form-control-sm">steady</textarea></td>
            <td><span class="badge bg-success">Done</span></td>
            <td><div class="chunk-actions"></div></td>
        </tr>
    `).join('');
    for (const theme of ['light', 'night', 'pc98', 'pc98-dark']) {
        applyTheme(theme, false);
        const tbl = document.querySelector('#editor-tab .editor-review-main table');
        const sels = Array.from(tbody.querySelectorAll('select[data-voice-roster="speaker"]')).map((sel) => {
            const cs = getComputedStyle(sel);
            const canvas = document.createElement('canvas');
            const ctx = canvas.getContext('2d');
            ctx.font = cs.font;
            const textW = ctx.measureText(sel.selectedOptions[0].text).width;
            const availW = sel.getBoundingClientRect().width - parseFloat(cs.paddingLeft) - parseFloat(cs.paddingRight);
            return {
                name: sel.selectedOptions[0].text,
                rectW: sel.getBoundingClientRect().width,
                availW,
                textW,
            };
        });
        out.layout3523[theme] = {
            docOverflow: Math.max(0, document.documentElement.scrollWidth - window.innerWidth),
            speakerThW: tbl.querySelector('thead th:nth-child(2)').getBoundingClientRect().width,
            sels,
        };
    }
    // #4009: an ordinary table-row ignores content-visibility. Check that line
    // layout can be skipped and that the column edges still match the header.
    const review = document.getElementById('editor-quality-panel');
    const findings = document.getElementById('editor-quality-list');
    findings.style.height = '5000px';
    const line = tbody.rows[0];
    const heads = tbody.closest('table').tHead.rows[0].cells;
    out.longBook = {
        layout: getComputedStyle(line).display,
        visibility: getComputedStyle(tbody).contentVisibility,
        aligned: Array.from(line.cells).every((cell, i) =>
            Math.abs(cell.getBoundingClientRect().left - heads[i].getBoundingClientRect().left) < 1),
        scrollable: review.scrollHeight > review.clientHeight && getComputedStyle(review).overflowY === 'auto',
    };
    // A filtered batch can be empty. Remembering that height would collapse
    // the unfiltered list until each offscreen batch comes back into view.
    const table = tbody.closest('table');
    table.classList.add('drift-only');
    out.longBook.filteredSize = getComputedStyle(tbody).containIntrinsicBlockSize;
    out.longBook.filteredVisibility = getComputedStyle(tbody).contentVisibility;
    table.classList.remove('drift-only');
    out.longBook.restoredSize = getComputedStyle(tbody).containIntrinsicBlockSize;
    findings.style.height = '';

    // #3521: measure all 5 WCAG contrast surfaces.
    const sysGpu = document.getElementById('sys-gpu');
    const sysGpuVal = document.getElementById('sys-gpu-val');
    sysGpu.classList.add('text-danger');
    sysGpu.classList.remove('text-light');
    sysGpuVal.textContent = 'CPU fallback!';

    const reportList = document.getElementById('reports-list');
    const reportItem = document.createElement('a');
    reportItem.href = '#';
    reportItem.className = 'list-group-item list-group-item-action report-list-item';
    reportItem.innerHTML = '<span>Report</span><small class="text-muted d-block">Meta</small>';
    reportList.appendChild(reportItem);

    const voicesList = document.getElementById('voices-list');
    const candBtn = document.createElement('button');
    candBtn.type = 'button';
    candBtn.className = 'btn btn-sm btn-outline-success py-0';
    candBtn.textContent = 'Use';
    const seedAlert = document.createElement('div');
    seedAlert.className = 'alert alert-warning';
    seedAlert.innerHTML = '<button type="button" class="btn btn-sm btn-outline-warning"><span data-i18n="voice.seed_apply">Apply stable seeds</span></button>';
    const candCard = document.createElement('div');
    candCard.className = 'card-header';
    candCard.appendChild(candBtn);
    voicesList.appendChild(candCard);
    voicesList.appendChild(seedAlert);

    const splitTopLevelCommas = (sel) => {
        const parts = [];
        let depth = 0;
        let start = 0;
        let quote = '';
        for (let i = 0; i < sel.length; i++) {
            const ch = sel[i];
            if (quote) {
                if (ch === '\\') {
                    i++;
                } else if (ch === quote) {
                    quote = '';
                }
                continue;
            }
            if (ch === '"' || ch === "'") {
                quote = ch;
            } else if (ch === '(') {
                depth++;
            } else if (ch === ')' && depth > 0) {
                depth--;
            } else if (ch === ',' && depth === 0) {
                parts.push(sel.slice(start, i));
                start = i + 1;
            }
        }
        parts.push(sel.slice(start));
        return parts;
    };
    const resolveColorOn = (el, rawVal) => {
        if (!rawVal) {
            return '';
        }
        const probe = document.createElement('span');
        probe.style.cssText = 'position:fixed;width:0;height:0;visibility:hidden;';
        probe.style.color = rawVal;
        el.appendChild(probe);
        const val = getComputedStyle(probe).color;
        probe.remove();
        return val;
    };
    const compareSpec = (a, b) => (a[0] - b[0]) || (a[1] - b[1]) || (a[2] - b[2]);
    const selectorSpecificity = (selector) => {
        let ids = 0;
        let classes = 0;
        let types = 0;
        let i = 0;
        const n = selector.length;
        while (i < n) {
            const ch = selector[i];
            if (ch === '"' || ch === "'") {
                const quote = ch;
                i++;
                while (i < n && selector[i] !== quote) {
                    if (selector[i] === '\\') {
                        i++;
                    }
                    i++;
                }
                i++;
            } else if (ch === '[') {
                classes++;
                i++;
                while (i < n && selector[i] !== ']') {
                    if (selector[i] === '"' || selector[i] === "'") {
                        const quote = selector[i];
                        i++;
                        while (i < n && selector[i] !== quote) {
                            if (selector[i] === '\\') {
                                i++;
                            }
                            i++;
                        }
                    }
                    i++;
                }
                i++;
            } else if (ch === ':') {
                if (selector[i + 1] === ':') {
                    types++;
                    i += 2;
                    while (i < n && /[\w-]/.test(selector[i])) {
                        i++;
                    }
                } else {
                    i++;
                    const start = i;
                    while (i < n && /[\w-]/.test(selector[i])) {
                        i++;
                    }
                    const pseudo = selector.slice(start, i).toLowerCase();
                    if (i < n && selector[i] === '(') {
                        let depth = 1;
                        const argStart = i + 1;
                        i++;
                        while (i < n && depth > 0) {
                            if (selector[i] === '(') {
                                depth++;
                            } else if (selector[i] === ')') {
                                depth--;
                            }
                            i++;
                        }
                        const arg = selector.slice(argStart, i - 1);
                        if (pseudo === 'where') {
                            continue;
                        }
                        if (pseudo === 'is' || pseudo === 'not' || pseudo === 'has') {
                            let best = [0, 0, 0];
                            for (const sub of splitTopLevelCommas(arg)) {
                                const cand = selectorSpecificity(sub.trim());
                                if (compareSpec(cand, best) > 0) {
                                    best = cand;
                                }
                            }
                            ids += best[0];
                            classes += best[1];
                            types += best[2];
                        } else {
                            classes++;
                        }
                    } else {
                        classes++;
                    }
                }
            } else if (ch === '#') {
                ids++;
                i++;
                while (i < n && /[\w-]/.test(selector[i])) {
                    i++;
                }
            } else if (ch === '.') {
                classes++;
                i++;
                while (i < n && /[\w-]/.test(selector[i])) {
                    i++;
                }
            } else if (/[a-zA-Z_]/.test(ch)) {
                types++;
                while (i < n && /[\w-]/.test(selector[i])) {
                    i++;
                }
            } else {
                i++;
            }
        }
        return [ids, classes, types];
    };
    const isHigherCascade = (cand, win) => {
        if (!win) {
            return true;
        }
        if (cand.imp !== win.imp) {
            return cand.imp > win.imp;
        }
        const specCmp = compareSpec(cand.spec, win.spec);
        if (specCmp !== 0) {
            return specCmp > 0;
        }
        return cand.order > win.order;
    };
    const matchingHoverDecl = (element) => {
        let colorWin = null;
        let bgWin = null;
        let order = 0;
        for (const sheet of document.styleSheets) {
            let rules;
            try {
                rules = sheet.cssRules;
            } catch (err) {
                continue;
            }
            for (const rule of rules) {
                if (!rule.selectorText || !rule.style) {
                    continue;
                }
                const rawColor = rule.style.color;
                const rawBg = rule.style.backgroundColor;
                if (!rawColor && !rawBg) {
                    continue;
                }
                let bestSpec = null;
                for (const part of splitTopLevelCommas(rule.selectorText)) {
                    const trimmed = part.trim();
                    if (!/:hover\b/i.test(trimmed)) {
                        continue;
                    }
                    const baseSel = trimmed
                        .replace(/:is\(\s*(?::(?:hover|focus)(?:\s*,\s*)?)+\s*\)/gi, '')
                        .replace(/:(?:hover|focus)\b/gi, '')
                        .trim();
                    try {
                        if (baseSel && element.matches(baseSel)) {
                            const spec = selectorSpecificity(trimmed);
                            if (!bestSpec || compareSpec(spec, bestSpec) > 0) {
                                bestSpec = spec;
                            }
                        }
                    } catch (err) {
                        continue;
                    }
                }
                if (!bestSpec) {
                    continue;
                }
                order++;
                if (rawColor) {
                    const cand = {
                        imp: rule.style.getPropertyPriority('color') === 'important' ? 1 : 0,
                        spec: bestSpec,
                        order,
                        value: rawColor,
                    };
                    if (isHigherCascade(cand, colorWin)) {
                        colorWin = cand;
                    }
                }
                if (rawBg) {
                    const cand = {
                        imp: rule.style.getPropertyPriority('background-color') === 'important' ? 1 : 0,
                        spec: bestSpec,
                        order,
                        value: rawBg,
                    };
                    if (isHigherCascade(cand, bgWin)) {
                        bgWin = cand;
                    }
                }
            }
        }
        return {
            colorRaw: colorWin ? colorWin.value : '',
            bgRaw: bgWin ? bgWin.value : '',
        };
    };
    const matchingOutlineColor = (element, pseudoFragment) => {
        let color = '';
        for (const sheet of document.styleSheets) {
            let rules;
            try {
                rules = sheet.cssRules;
            } catch (err) {
                continue;
            }
            for (const rule of rules) {
                if (!rule.selectorText || !rule.style || !rule.style.outlineColor) {
                    continue;
                }
                for (const part of rule.selectorText.split(',')) {
                    const trimmed = part.trim();
                    if (!trimmed.includes(pseudoFragment)) {
                        continue;
                    }
                    const baseSel = trimmed.replace(/:focus-visible/g, '').trim();
                    try {
                        if (baseSel && element.matches(baseSel)) {
                            color = rule.style.outlineColor;
                        }
                    } catch (err) {
                        continue;
                    }
                }
            }
        }
        return color;
    };

    const navBrand = document.querySelector('.navbar .navbar-brand');
    const advNav = document.getElementById('advancedNavDropdown');
    const navBgEl = document.querySelector('.navbar');
    const seedSpan = seedAlert.querySelector('span[data-i18n="voice.seed_apply"]');
    const reportMuted = reportItem.querySelector('.text-muted');

    document.querySelectorAll('.tab-content').forEach((tab) => {
        tab.style.display = tab.id === 'voices-tab' ? 'block' : 'none';
    });

    for (const theme of existingThemes) {
        applyTheme(theme, false);
        const gpuFg = parseRgba(getComputedStyle(sysGpuVal).color);
        const gpuBg = effectiveBg(sysGpuVal);
        const brandOutlineRaw = matchingOutlineColor(navBrand, '.navbar-brand:focus-visible');
        const advOutlineRaw = matchingOutlineColor(advNav, '#advancedNavDropdown:focus-visible');
        const row = {
            gpuRatio: contrast(gpuFg, gpuBg),
            gpuFg: getComputedStyle(sysGpuVal).color,
            navBg: getComputedStyle(navBgEl).backgroundColor,
            brandOutlineRaw,
            advOutlineRaw,
        };
        if (theme === 'light') {
            const btnCs = getComputedStyle(candBtn);
            const hoverFg = resolveColorOn(candBtn, btnCs.getPropertyValue('--bs-btn-hover-color').trim());
            const hoverBg = resolveColorOn(candBtn, btnCs.getPropertyValue('--bs-btn-hover-bg').trim());
            const activeFg = resolveColorOn(candBtn, btnCs.getPropertyValue('--bs-btn-active-color').trim());
            const activeBg = resolveColorOn(candBtn, btnCs.getPropertyValue('--bs-btn-active-bg').trim());
            row.useCandRatio = contrast(parseRgba(btnCs.color), effectiveBg(candBtn));
            row.useCandColor = btnCs.color;
            row.useCandHoverBg = hoverBg;
            row.useCandHoverRatio = contrast(parseRgba(hoverFg), parseRgba(hoverBg));
            row.useCandActiveRatio = contrast(parseRgba(activeFg), parseRgba(activeBg));
        }
        if (theme === 'cyberpunk') {
            row.seedRatio = contrast(parseRgba(getComputedStyle(seedSpan).color), effectiveBg(seedSpan));
            row.seedColor = getComputedStyle(seedSpan).color;
            row.seedBg = getComputedStyle(seedAlert).backgroundColor;
            row.seedAlertColor = getComputedStyle(seedAlert).color;
            row.expectedTextPrimary = resolveVar('--text-primary');
            row.seedAlertRatio = contrast(parseRgba(row.seedAlertColor), effectiveBg(seedAlert));
        }
        if (['night', 'super-night', 'cyberpunk', 'leek'].includes(theme)) {
            const hoverDecl = matchingHoverDecl(reportItem);
            const hoverColor = resolveColorOn(reportItem, hoverDecl.colorRaw) || getComputedStyle(reportItem).color;
            const hoverBg = resolveColorOn(reportItem, hoverDecl.bgRaw);
            const hoverBgRgba = parseRgba(hoverBg);
            const effectiveHoverBg = hoverBgRgba
                ? composite(hoverBgRgba, effectiveBg(reportItem.parentElement))
                : effectiveBg(reportItem);
            row.reportHoverColorRaw = hoverDecl.colorRaw;
            row.reportHoverBgRaw = hoverDecl.bgRaw;
            row.reportHoverColor = hoverColor;
            row.reportHoverBg = hoverBg;
            row.reportHoverRatio = contrast(
                composite(parseRgba(hoverColor), effectiveHoverBg),
                effectiveHoverBg
            );
            row.reportMutedHoverRatio = contrast(
                composite(parseRgba(getComputedStyle(reportMuted).color), effectiveHoverBg),
                effectiveHoverBg
            );
        }
        out.contrast3521[theme] = row;
    }

    // #3521 PC-98 guard: navbar status-pill danger override must not leak onto PC-98 themes
    // (tested both on #sys-gpu-val inside .status-cluster and on a standalone .navbar .status-pill).
    out.pc98Gpu = {};
    const unscopedPill = document.createElement('span');
    unscopedPill.className = 'status-pill';
    unscopedPill.innerHTML = '<span class="text-danger">Probe</span>';
    navBgEl.appendChild(unscopedPill);
    const unscopedDanger = unscopedPill.querySelector('.text-danger');
    for (const theme of ['pc98', 'pc98-dark']) {
        applyTheme(theme, false);
        const gpuFg = getComputedStyle(sysGpuVal).color;
        out.pc98Gpu[theme] = {
            gpuFg,
            unscopedFg: getComputedStyle(unscopedDanger).color,
            expectedDanger: resolveVar('--danger'),
            gpuRatio: contrast(parseRgba(gpuFg), effectiveBg(sysGpuVal)),
        };
    }
    unscopedPill.remove();

    // #3524: PC-98 Light voices header controls use standard face and accent ink.
    applyTheme('pc98', false);
    out.voices3524.pc98 = ['voices-expand-sections', 'voices-collapse-sections', 'voices-open-casting'].map((id) => {
        const el = document.getElementById(id);
        const cs = getComputedStyle(el);
        return { id, bg: cs.backgroundColor, color: cs.color };
    });
    out.voices3524.pc98Face = resolveVar('--pc98-face');
    out.voices3524.pc98Accent = resolveVar('--accent-strong');

    // #4023, #4022, #4006: badges, the batch-review totals box and .btn-outline-dark.
    const textRatio = (el) => {
        const bg = effectiveBg(el);
        return contrast(composite(parseRgba(getComputedStyle(el).color), bg), bg);
    };
    // An outline or label against its background. A disabled button also fades by its opacity.
    const fadedRatio = (color, bg, opacity = 1) => {
        const [r, g, b, a] = parseRgba(color);
        return contrast(composite([r, g, b, a * opacity], bg), bg);
    };
    const badgeClasses = [
        'bg-warning', 'bg-info', 'bg-primary',
        'bg-warning text-dark', 'bg-info text-dark', 'bg-primary text-white',
    ];
    const badges = [];
    for (const host of ['.card-header', '.card-body']) {
        for (const cls of badgeClasses) {
            const badge = document.createElement('span');
            badge.className = 'badge ' + cls;
            badge.textContent = 'Status';
            document.querySelector('#audio-tab ' + host).appendChild(badge);
            badges.push([`${host} ${cls}`, badge]);
        }
    }
    // A translucent tint keeps the light ink, so the solid badge rules must skip it.
    const tintedBadges = ['bg-warning', 'bg-info', 'bg-primary'].map((cls) => {
        const badge = document.createElement('span');
        badge.className = `badge ${cls} bg-opacity-10`;
        badge.innerHTML = 'Status <span class="text-white">detail</span>';
        document.querySelector('#audio-tab .card-body').appendChild(badge);
        return [cls, badge];
    });
    const totals = document.getElementById('review-batch-totals');
    totals.innerHTML = '<div>Totals <span class="text-muted">(book)</span></div>';
    const surfaces = {
        tertiary: totals,
        secondary: document.createElement('div'),
    };
    surfaces.secondary.className = 'bg-body-secondary';
    surfaces.secondary.textContent = 'Secondary';
    totals.after(surfaces.secondary);
    const outlineDark = Array.from(document.querySelectorAll('.btn-outline-dark'));
    // Focus needs a rendered target: show each link, its tab and any closed section around it.
    document.querySelectorAll('.tab-content').forEach((tab) => {
        tab.style.display = tab.id === 'audio-tab' ? 'block' : 'none';
    });
    for (const btn of outlineDark) {
        for (let node = btn; node && node.id !== 'audio-tab'; node = node.parentElement) {
            if (node.style.display === 'none') {
                node.style.display = '';
            }
            if (node.tagName === 'DETAILS') {
                node.open = true;
            }
            if (node.classList.contains('collapse')) {
                node.classList.add('show');
            }
        }
    }
    // A focused or pressed button fades to its new colours. Without this the probe reads the resting ones.
    const settled = document.createElement('style');
    settled.textContent = '*, *::before, *::after { transition: none !important; }';
    document.head.appendChild(settled);
    out.contrast4006 = {};
    for (const theme of allThemes) {
        applyTheme(theme, false);
        const row = { badges: {}, tinted: {}, surfaces: {}, buttons: {} };
        for (const [name, badge] of badges) {
            row.badges[name] = textRatio(badge);
        }
        for (const [name, badge] of tintedBadges) {
            row.tinted[name] = Math.min(textRatio(badge), textRatio(badge.firstElementChild));
        }
        row.totalsMuted = textRatio(totals.querySelector('.text-muted'));
        for (const [name, el] of Object.entries(surfaces)) {
            row.surfaces[name] = {
                ratio: textRatio(el),
                bg: getComputedStyle(el).backgroundColor,
                token: resolveVar(`--bs-${name}-bg`),
            };
        }
        outlineDark.forEach((btn, i) => {
            const outside = effectiveBg(btn.parentElement);
            const restCs = getComputedStyle(btn);
            const states = { rest: textRatio(btn), border: fadedRatio(restCs.borderTopColor, outside) };
            // PC-98 draws the edge as a bevel inside its frame. The first shadow is the lit edge.
            states.bevel = theme.startsWith('pc98') ? fadedRatio(restCs.boxShadow, outside) : 0;
            const hover = matchingHoverDecl(btn);
            const hoverBg = composite(parseRgba(resolveColorOn(btn, hover.bgRaw)), effectiveBg(btn.parentElement));
            states.hover = contrast(composite(parseRgba(resolveColorOn(btn, hover.colorRaw)), hoverBg), hoverBg);
            btn.focus();
            states.focus = btn.matches(':focus-visible') ? textRatio(btn) : 0;
            btn.blur();
            btn.classList.add('active');
            states.active = textRatio(btn);
            btn.classList.remove('active');
            btn.classList.add('disabled');
            const offCs = getComputedStyle(btn);
            states.disabled = fadedRatio(offCs.color, effectiveBg(btn), Number(offCs.opacity));
            states.disabledBorder = fadedRatio(offCs.borderTopColor, outside, Number(offCs.opacity));
            btn.classList.remove('disabled');
            row.buttons[btn.id || btn.dataset.i18n || String(i)] = states;
        });
        out.contrast4006[theme] = row;
    }

    // #4459: let the tag editor choose the badge and button classes, including the uncoloured case.
    const mark = {
        tags: ['neutral', ...CastingResearch.COLORS],
        tag_colors: Object.fromEntries(CastingResearch.COLORS.map(color => [color, color])),
    };
    const research = CastingResearch.create({getMark: () => mark});
    const controls = research.cardMarkControls({id: 'probe', name: 'Voice'}, document.createElement('textarea'));
    const castingTab = document.getElementById('casting-tab');
    castingTab.style.display = 'block';
    castingTab.appendChild(controls);
    controls.querySelector('details').open = true;
    out.castingTags = {};
    for (const theme of allThemes) {
        applyTheme(theme, false);
        const row = {};
        for (const editor of controls.querySelectorAll('.casting-tag-editor')) {
            const color = editor.querySelector('select').value || 'neutral';
            const badge = editor.querySelector('.casting-custom-tag');
            const remove = badge.querySelector('button');
            const icon = remove.querySelector('i');
            row[color] = {label: textRatio(badge.querySelector('span')), remove: textRatio(remove), icon: textRatio(icon)};
            remove.focus();
            row[color].focus = remove.matches(':focus-visible') ? textRatio(icon) : 0;
            remove.blur();
        }
        out.castingTags[theme] = row;
    }
    // Light and PC-98 polish: one card with every control these themes used to lose.
    const inks = ['text-info', 'text-primary', 'text-success', 'text-danger', 'btn btn-link', 'btn btn-outline-danger'];
    const inkHtml = inks.map((cls) => `<span class="${cls}" data-ink="${cls}">Status</span>`).join('');
    const offHtml = [
        'primary', 'secondary', 'success', 'danger', 'warning', 'info', 'outline-primary', 'outline-secondary',
        'outline-success', 'outline-danger', 'outline-warning', 'outline-info',
    ].map((cls) => `<button type="button" class="btn btn-${cls}" data-off="${cls}" disabled>Off</button>`).join('');
    const polish = document.createElement('div');
    polish.innerHTML = `
        <div class="card">
            <div class="card-header" data-host="panel">
                <button type="button" class="btn btn-outline-secondary" data-focus="header button">Go</button>
                <div class="dropdown-menu show position-static"><button type="button" class="dropdown-item" data-focus="header menu item">Go</button></div>
                ${offHtml}
            </div>
            <div class="card-body" data-host="card">
                <button type="button" class="btn btn-primary" data-focus="solid button">Go</button>
                <button type="button" class="btn btn-outline-secondary" data-focus="outline button">Go</button>
                <button type="button" class="btn btn-link" data-focus="link button">Go</button>
                <a href="#" data-focus="link">Go</a>
                <input class="form-control" data-focus="text field">
                <select class="form-select" data-focus="select"><option>One</option></select>
                <input type="checkbox" class="form-check-input" data-focus="checkbox" data-box="checkbox">
                <div class="form-check form-switch"><input type="checkbox" class="form-check-input" data-box="switch"></div>
                <input class="form-control" value="Text" readonly data-field="read-only">
                <input class="form-control" value="Text" disabled data-field="disabled">
                <select class="form-select" disabled data-field="disabled select"><option>One</option></select>
                <div class="form-check"><input type="checkbox" class="form-check-input" id="polish-off" disabled>
                    <label class="form-check-label" for="polish-off" data-field="disabled checkbox label">Text</label></div>
                <input type="checkbox" class="form-check-input" checked disabled data-tick="Bootstrap box">
                <input type="checkbox" checked disabled data-tick="plain box">
                ${offHtml}<button type="button" class="btn btn-link" data-off="link" disabled>Off</button>
                ${inkHtml}
            </div>
            <div class="bg-light" data-host="light panel">${inkHtml}</div>
        </div>
        <details class="card"><summary class="card-header" data-focus="summary title bar">Go</summary></details>`;
    document.getElementById('audio-tab').appendChild(polish);
    const advancedItem = document.querySelector('.navbar .dropdown-menu .dropdown-item');
    advancedItem.closest('.dropdown-menu').classList.add('show');
    // The Voices tab has its own focus rule, which takes the ring colour from --accent.
    document.getElementById('voices-tab').style.display = 'block';
    const statusPill = document.querySelector('.navbar .status-pill');
    const hostOf = (el) => el.closest('[data-host]').dataset.host;
    // Returns 0 when the browser draws no ring of its own or only a hairline.
    const ringRatio = (el) => {
        el.focus();
        const cs = getComputedStyle(el);
        const drawn = el.matches(':focus-visible') && cs.outlineStyle !== 'none' && parseFloat(cs.outlineWidth) >= 2;
        // A negative offset draws the ring on the control itself.
        const behind = effectiveBg(parseFloat(cs.outlineOffset) < 0 ? el : el.parentElement);
        const ratio = drawn ? fadedRatio(cs.outlineColor, behind) : 0;
        el.blur();
        return ratio;
    };
    // Opacity fades the fill and the label together, over whatever is behind the button.
    const fadedLabelRatio = (el) => {
        const cs = getComputedStyle(el);
        const behind = effectiveBg(el.parentElement);
        const fade = (color) => composite([...color.slice(0, 3), Number(cs.opacity)], behind);
        const fill = effectiveBg(el);
        return contrast(fade(composite(parseRgba(cs.color), fill)), fade(fill));
    };
    // The colour of an SVG knob or tick against the control it is drawn on. Returns 0 when there is none.
    const markRatio = (el) => {
        const mark = getComputedStyle(el).backgroundImage.match(/fill='([^']+)'/);
        return mark ? fadedRatio(resolveColorOn(polish, decodeURIComponent(mark[1])), effectiveBg(el)) : 0;
    };
    const offBox = document.getElementById('polish-off');
    out.polish = {};
    for (const theme of allThemes) {
        applyTheme(theme, false);
        reportItem.classList.add('active');
        const row = {
            focus: {}, inks: {}, boxes: {}, fields: {}, off: {}, ticks: {},
            offBox: { opacity: getComputedStyle(offBox).opacity, bg: getComputedStyle(offBox).backgroundColor },
            face: resolveVar('--pc98-face'),
            activeReportMuted: textRatio(reportItem.querySelector('.text-muted')),
            statusIcons: Array.from(statusPill.querySelectorAll('i.text-secondary'), textRatio),
            statusDividers: Array.from(statusPill.querySelectorAll(':scope > span + span'),
                (el) => fadedRatio(getComputedStyle(el).borderLeftColor, effectiveBg(statusPill))),
        };
        reportItem.classList.remove('active');
        for (const el of polish.querySelectorAll('[data-focus]')) {
            row.focus[el.dataset.focus] = ringRatio(el);
        }
        row.focus['Voices header button'] = ringRatio(document.getElementById('voices-expand-sections'));
        row.focus['nav link'] = ringRatio(document.getElementById('nav-link-home'));
        row.focus['nav menu item'] = ringRatio(advancedItem);
        for (const el of polish.querySelectorAll('[data-ink]')) {
            row.inks[`${hostOf(el)}: ${el.dataset.ink}`] = textRatio(el);
        }
        for (const el of polish.querySelectorAll('[data-box]')) {
            row.boxes[`${el.dataset.box} border`] = fadedRatio(getComputedStyle(el).borderTopColor, effectiveBg(el.parentElement));
        }
        row.boxes['switch knob'] = markRatio(polish.querySelector('[data-box="switch"]'));
        for (const el of polish.querySelectorAll('[data-tick]')) {
            row.ticks[el.dataset.tick] = markRatio(el);
        }
        for (const el of polish.querySelectorAll('[data-field]')) {
            row.fields[el.dataset.field] = fadedLabelRatio(el);
        }
        for (const el of polish.querySelectorAll('[data-off]')) {
            row.off[`${hostOf(el)}: ${el.dataset.off}`] = fadedLabelRatio(el);
        }
        out.polish[theme] = row;
    }
    advancedItem.closest('.dropdown-menu').classList.remove('show');
    // The narrow-window menu button also sits on the dark navbar.
    const menuButton = document.querySelector('.navbar-toggler');
    menuButton.style.display = 'block';
    out.menuButtonRing = {};
    for (const theme of allThemes) {
        applyTheme(theme, false);
        out.menuButtonRing[theme] = ringRatio(menuButton);
    }
    menuButton.style.display = '';
    // Alerts can hold buttons, such as Rebuild cast list. The Voices tab has a stronger ring rule of its own.
    const alerts = document.createElement('div');
    alerts.innerHTML = ['info', 'success', 'danger', 'warning'].map((kind) => `
        <div class="alert alert-${kind}"><button type="button" class="btn btn-sm btn-outline-secondary" data-alert="${kind}">Go</button></div>`).join('');
    document.getElementById('voices-tab').appendChild(alerts);
    out.alertRings = {};
    for (const theme of allThemes) {
        applyTheme(theme, false);
        out.alertRings[theme] = Object.fromEntries(Array.from(alerts.querySelectorAll('[data-alert]'),
            (el) => [el.dataset.alert, ringRatio(el)]));
    }
    alerts.remove();
    // #4592: a collar (a box-shadow without blur) lies under the ring, so it is what the ring touches where it reaches.
    const ringBands = (el) => {
        el.focus();
        const cs = getComputedStyle(el);
        const drawn = el.matches(':focus-visible') && cs.outlineStyle === 'solid' ? parseFloat(cs.outlineWidth) : 0;
        const offset = parseFloat(cs.outlineOffset);
        const collar = cs.boxShadow.match(/(rgba?\([^)]+\)) 0px 0px 0px (\d+)px(?! inset)/);
        const page = effectiveBg(el.parentElement);
        const around = collar ? parseRgba(collar[1]) : page;
        const spread = collar ? Number(collar[2]) : 0;
        const ring = parseRgba(cs.outlineColor);
        el.blur();
        return {
            width: drawn,
            gap: offset,
            page: contrast(ring, page),
            inside: contrast(ring, spread > 0 ? around : page),
            outside: contrast(ring, spread > offset + drawn ? around : page),
            collarBeyond: spread - offset - drawn,
            onNavbar: Math.max(contrast(ring, effectiveBg(navBgEl)), contrast(around, effectiveBg(navBgEl))),
        };
    };
    const skipLink = document.getElementById('skip-main-link');
    const navLinks = Array.from(document.querySelectorAll('#navbarNav .nav-link:not(.dropdown-item)'));
    out.pc98Rings = {};
    for (const theme of ['pc98', 'pc98-dark']) {
        applyTheme(theme, false);
        const bar = { 'theme button': ringBands(document.getElementById('theme-toggle')) };
        for (const link of navLinks) {
            const active = link.classList.contains('active');
            for (const state of [false, true]) {
                link.classList.toggle('active', state);
                bar[`${link.id} ${state ? 'active' : 'resting'}`] = ringBands(link);
            }
            link.classList.toggle('active', active);
        }
        out.pc98Rings[theme] = { bar, skip: ringBands(skipLink) };
    }
    applyTheme('cyberpunk', false);
    out.cyberAlerts = {};
    for (const kind of ['primary', 'secondary', 'success', 'danger', 'warning', 'info', 'light', 'dark']) {
        const alert = document.createElement('div');
        alert.className = `alert alert-dismissible alert-${kind}`;
        alert.innerHTML = `Text <span class="text-muted">x</span> <span class="text-warning">x</span> <span class="text-success">x</span>
            <a href="#">x</a> <a href="#" class="alert-link">x</a>
            <button type="button" class="btn btn-sm btn-outline-secondary">x</button><button type="button" class="btn-close"></button>`;
        document.querySelector('#audio-tab .card-body').appendChild(alert);
        const fill = effectiveBg(alert);
        const closeButton = alert.querySelector('.btn-close');
        const close = getComputedStyle(closeButton);
        const whiteIcon = /fill=['"]%23(?:fff|ffffff)['"]/i.test(close.backgroundImage);
        const mark = whiteIcon || close.filter.startsWith('invert(1)') ? 255 : 0;
        const closeRatio = contrast(composite([mark, mark, mark, Number(close.opacity)], fill), fill);
        closeButton.focus();
        const closeFilter = close.filter;
        closeButton.blur();
        out.cyberAlerts[kind] = {
            fill: fill.map(Math.round).join(','),
            fillOnCard: contrast(fill, effectiveBg(alert.parentElement)),
            border: fadedRatio(getComputedStyle(alert).borderTopColor, fill),
            text: Math.min(...[alert, ...alert.querySelectorAll('span, a, .btn')].map(textRatio)),
            close: closeRatio,
            closeFilter,
            ring: Math.min(...Array.from(alert.querySelectorAll('a, button'), ringRatio)),
        };
        alert.remove();
    }
    polish.remove();
    out.dataset = getDatasetButtons();
    settled.remove();

    const pre = document.createElement('pre');
    pre.id = 'ui-themes-results';
    pre.textContent = JSON.stringify(out);
    document.body.appendChild(pre);
})();
"""
    source = source.replace("</body>", f"<script>{i18n}\n{theme_js}\n{casting}\n{_get_dataset_buttons_js()}\n{probe}</script></body>")
    with tempfile.TemporaryDirectory(prefix="aa2-ui-themes-") as directory:
        fixture = Path(directory) / "fixture.html"
        fixture.write_text(source, encoding="utf-8")
        result = subprocess.run(
            [
                find_browser(),
                "--headless=new",
                "--disable-gpu",
                "--no-sandbox",
                "--disable-dev-shm-usage",
                "--disable-background-networking",
                "--no-first-run",
                "--no-default-browser-check",
                "--user-data-dir=" + str(Path(directory) / "profile"),
                "--window-size=1280,900",
                "--virtual-time-budget=3000",
                "--dump-dom",
                fixture.as_uri(),
            ],
            capture_output=True,
            encoding="utf-8",
            errors="replace",
            timeout=45,
        )
    if result.returncode:
        raise RuntimeError(f"Browser failed ({result.returncode}): {result.stderr[-2000:]}")
    match = re.search(r'<pre id="ui-themes-results">(.*?)</pre>', result.stdout, re.S)
    if not match:
        raise RuntimeError(f"Theme probe did not finish: {result.stderr[-2000:]}")
    return json.loads(html.unescape(match.group(1)))


def _load_390_checkbox_fixture():
    source = (STATIC / "index.html").read_text(encoding="utf-8")
    source = re.sub(r"<script\b[^>]*>.*?</script>", "", source, flags=re.S | re.I)
    source = _inline_stylesheets(source)
    source = source.replace("/static/", STATIC.as_uri() + "/")
    core = ((build_frontend_js_dir() / 'app-core.js')).read_text(encoding="utf-8")
    theme_list = re.search(r"const THEMES = \[[\s\S]*?\];", core)
    if not theme_list:
        raise RuntimeError("Could not extract THEMES from app-core.js")
    i18n = (STATIC / "js/app-i18n.js").read_text(encoding="utf-8")
    theme_js = theme_list.group(0) + "\n" + "\n".join(
        extract_function(core, name)
        for name in ("applyTheme", "getThemeLabel", "renderThemeControl")
    )
    probe = r"""
(() => {
    document.querySelectorAll('.tab-content').forEach((tab) => {
        tab.style.display = tab.id === 'voices-tab' ? 'block' : 'none';
    });
    const wrap = document.getElementById('voices-keep-wrap');
    wrap.style.display = '';
    const cast = document.getElementById('voices-keep-cast');
    cast.textContent = 'Narrator, Mira, Oren, Captain Vane';
    const box = document.getElementById('voices-keep-in-library');
    const out = { width: window.innerWidth, themes: {} };
    for (const theme of THEMES) {
        applyTheme(theme.key, false);
        const cs = getComputedStyle(box);
        const rect = box.getBoundingClientRect();
        out.themes[theme.key] = {
            w: rect.width,
            h: rect.height,
            flexShrink: cs.flexShrink,
        };
    }
    out.dataset = getDatasetButtons();
    const resultDoc = window.parent.document;
    const pre = resultDoc.createElement('pre');
    pre.id = 'checkbox-390-results';
    pre.textContent = JSON.stringify(out);
    resultDoc.body.appendChild(pre);
})();
"""
    source = source.replace("</body>", f"<script>{i18n}\n{theme_js}\n{_get_dataset_buttons_js()}\n{probe}</script></body>")
    # Wrap in a 390 px srcdoc iframe so Chromium does not clamp the viewport wider on Windows.
    wrapper = (
        '<html><body style="margin:0"><iframe style="border:0;width:390px;height:844px" '
        + 'srcdoc="' + html.escape(source, quote=True) + '"></iframe></body></html>'
    )
    with tempfile.TemporaryDirectory(prefix="aa2-ui-chk390-") as directory:
        fixture = Path(directory) / "fixture.html"
        fixture.write_text(wrapper, encoding="utf-8")
        result = subprocess.run(
            [
                find_browser(),
                "--headless=new",
                "--disable-gpu",
                "--no-sandbox",
                "--disable-dev-shm-usage",
                "--disable-background-networking",
                "--no-first-run",
                "--no-default-browser-check",
                "--user-data-dir=" + str(Path(directory) / "profile"),
                "--window-size=1400,900",
                "--virtual-time-budget=3000",
                "--dump-dom",
                fixture.as_uri(),
            ],
            capture_output=True,
            encoding="utf-8",
            errors="replace",
            timeout=45,
        )
    if result.returncode:
        raise RuntimeError(f"Browser failed ({result.returncode}): {result.stderr[-2000:]}")
    match = re.search(r'<pre id="checkbox-390-results">(.*?)</pre>', result.stdout, re.S)
    if not match:
        raise RuntimeError(f"Checkbox probe did not finish: {result.stderr[-2000:]}")
    return json.loads(html.unescape(match.group(1)))


class UiThemesContrastTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = _load_rendered_fixture()
        cls.chk390 = _load_390_checkbox_fixture()

    def test_leek_switch_updates_closed_details_llm_fields_immediately(self):
        """#3522: switching from leek to every theme paints target tokens on all 5 LLM fields."""
        for target, row in self.data["switch3522"].items():
            expected = row["expected"]
            for field_id, got in row["fields"].items():
                with self.subTest(target=target, field=field_id, phase="closed"):
                    self.assertEqual(expected, got)
            for field_id, got in row["afterOpen"].items():
                with self.subTest(target=target, field=field_id, phase="after-open"):
                    self.assertEqual(expected, got)

    def test_editor_speaker_select_fits_medium_names_at_1280px(self):
        """#3523: speaker select column fits Captain Vane and UNKNOWN without overflow."""
        for theme, row in self.data["layout3523"].items():
            with self.subTest(theme=theme):
                self.assertEqual(0, row["docOverflow"])
                for sel in row["sels"]:
                    self.assertGreaterEqual(
                        sel["availW"],
                        sel["textW"],
                        f"{theme} truncated {sel['name']}: avail={sel['availW']:.1f} < text={sel['textW']:.1f}",
                    )

    def test_editor_rows_allow_offscreen_layout_skipping_and_bound_the_review_queue(self):
        layout = self.data["longBook"]
        self.assertNotEqual("table-row", layout["layout"])
        self.assertEqual("auto", layout["visibility"])
        self.assertEqual("none", layout["filteredSize"])
        self.assertEqual("visible", layout["filteredVisibility"])
        self.assertTrue(layout["restoredSize"].startswith("auto "), layout)
        self.assertTrue(layout["aligned"])
        self.assertTrue(layout["scrollable"])

    def test_voices_keep_in_library_stays_square_at_390px(self):
        """#3523: #voices-keep-in-library keeps flex-shrink: 0 and square dimensions at 390 px."""
        self.assertEqual(390, self.chk390["width"])
        for theme, row in self.chk390["themes"].items():
            with self.subTest(theme=theme):
                self.assertEqual("0", row["flexShrink"])
                self.assertAlmostEqual(row["w"], row["h"], places=1)
                self.assertGreaterEqual(row["w"], 14.0)

    def test_wcag_contrast_fixes_across_existing_themes(self):
        """#3521: navbar status, outline rings, report hover, Use candidate, and seed_apply pass."""
        for theme, row in self.data["contrast3521"].items():
            with self.subTest(theme=theme, surface="sys-gpu-val"):
                self.assertGreaterEqual(row["gpuRatio"], 4.5, f"{theme}: {row['gpuRatio']:.2f} ({row['gpuFg']})")
            with self.subTest(theme=theme, surface="navbar-brand-focus"):
                self.assertEqual("rgb(255, 255, 255)", row["brandOutlineRaw"])
        for theme, row in self.data["pc98Gpu"].items():
            with self.subTest(theme=theme, surface="sys-gpu-val-pc98"):
                self.assertEqual(row["expectedDanger"], row["gpuFg"])
                self.assertEqual(row["expectedDanger"], row["unscopedFg"])
                self.assertGreaterEqual(row["gpuRatio"], 4.5, f"{theme}: {row['gpuRatio']:.2f} ({row['gpuFg']})")
        self.assertEqual("rgb(255, 255, 255)", self.data["contrast3521"]["night"]["advOutlineRaw"])
        light_row = self.data["contrast3521"]["light"]
        self.assertGreaterEqual(light_row["useCandRatio"], 4.5)
        self.assertGreaterEqual(light_row["useCandHoverRatio"], 4.5, light_row["useCandHoverBg"])
        self.assertGreaterEqual(light_row["useCandActiveRatio"], 4.5)
        cyber_row = self.data["contrast3521"]["cyberpunk"]
        self.assertGreaterEqual(cyber_row["seedRatio"], 4.5)
        self.assertEqual(cyber_row["expectedTextPrimary"], cyber_row["seedAlertColor"])
        self.assertGreaterEqual(cyber_row["seedAlertRatio"], 4.5)
        for theme in ("night", "super-night", "cyberpunk", "leek"):
            hover_row = self.data["contrast3521"][theme]
            with self.subTest(theme=theme, surface="report-list-item-hover"):
                self.assertTrue(hover_row["reportHoverBgRaw"], f"{theme}: no hover background rule matched")
                self.assertGreaterEqual(hover_row["reportHoverRatio"], 4.5, f"{theme}: {hover_row}")
                self.assertGreaterEqual(hover_row["reportMutedHoverRatio"], 4.5, f"{theme}: {hover_row}")

    def test_pc98_light_voices_header_uses_standard_face(self):
        """#3524: PC-98 Light #voices-tab header buttons match --pc98-face / --accent-strong."""
        row = self.data["voices3524"]
        for btn in row["pc98"]:
            with self.subTest(id=btn["id"]):
                self.assertEqual(row["pc98Face"], btn["bg"])
                self.assertEqual(row["pc98Accent"], btn["color"])

    def test_warning_info_and_primary_badges_meet_aa_in_every_theme(self):
        """#4023: a badge is readable from its colour class alone, with or without a text class."""
        self.assertEqual(8, len(self.data["contrast4006"]))
        for theme, row in self.data["contrast4006"].items():
            self.assertEqual(12, len(row["badges"]))
            for name, ratio in row["badges"].items():
                with self.subTest(theme=theme, badge=name):
                    self.assertGreaterEqual(ratio, 4.5)
        for theme in ("night", "super-night", "cyberpunk", "leek"):
            self.assertEqual(3, len(self.data["contrast4006"][theme]["tinted"]))
            for name, ratio in self.data["contrast4006"][theme]["tinted"].items():
                with self.subTest(theme=theme, badge=name, tint="bg-opacity-10"):
                    self.assertGreaterEqual(ratio, 4.5)

    def test_casting_tag_remove_buttons_meet_aa_in_every_theme(self):
        """#4459: the remove icon and label must contrast with the tag behind them."""
        self.assertEqual(set(EXPECTED_THEMES), set(self.data["castingTags"]))
        for theme, tags in self.data["castingTags"].items():
            self.assertEqual({"neutral", "red", "amber", "green", "blue", "purple"}, set(tags))
            for color, ratios in tags.items():
                for part in ("label", "remove", "icon", "focus"):
                    with self.subTest(theme=theme, color=color, part=part):
                        self.assertGreaterEqual(ratios[part], 4.5)

    def test_batch_review_totals_box_meets_aa_in_every_theme(self):
        """#4022: the totals box paints the theme surface, so its text and muted text pass."""
        self.assertEqual(8, len(self.data["contrast4006"]))
        for theme, row in self.data["contrast4006"].items():
            with self.subTest(theme=theme, text="muted"):
                self.assertGreaterEqual(row["totalsMuted"], 4.5)
            for name, surface in row["surfaces"].items():
                with self.subTest(theme=theme, surface=name):
                    self.assertGreaterEqual(surface["ratio"], 4.5, surface)
        # Bootstrap reads an RGB copy of each surface token. The copies must not drift from the tokens.
        for theme in ("night", "super-night", "cyberpunk", "leek", "pc98-dark"):
            for name, surface in self.data["contrast4006"][theme]["surfaces"].items():
                with self.subTest(theme=theme, surface=name, check="matches-token"):
                    self.assertEqual(surface["token"], surface["bg"])

    def test_outline_dark_buttons_meet_aa_in_every_theme_and_state(self):
        """#4006: Download MP3 and the other three .btn-outline-dark links pass at rest, hover, focus and press."""
        self.assertEqual(8, len(self.data["contrast4006"]))
        for theme, row in self.data["contrast4006"].items():
            self.assertIn("download-link", row["buttons"])
            self.assertEqual(4, len(row["buttons"]))
            for button, states in row["buttons"].items():
                for state in ("rest", "hover", "focus", "active"):
                    with self.subTest(theme=theme, button=button, state=state):
                        self.assertGreaterEqual(states[state], 4.5)
                # PC-98 Dark frames every button in black, so its lit bevel is the edge you can see.
                edge, minimum = ("bevel", 3.0) if theme == "pc98-dark" else ("border", 4.5)
                with self.subTest(theme=theme, button=button, state=f"resting {edge}"):
                    self.assertGreaterEqual(states[edge], minimum)
                # PC-98 has its own disabled ink. Everywhere else a disabled link is muted, not invisible.
                if not theme.startswith("pc98"):
                    for part in ("disabled", "disabledBorder"):
                        with self.subTest(theme=theme, button=button, state=part):
                            self.assertGreaterEqual(states[part], 3.0)

    def test_light_and_pc98_draw_a_visible_focus_ring_on_every_kind_of_control(self):
        """Light buttons lost their ring to the keycap lip; PC-98 title bars drew blue on navy."""
        for theme in ("light", "pc98", "pc98-dark"):
            rings = self.data["polish"][theme]["focus"]
            self.assertEqual(13, len(rings))
            for control, ratio in rings.items():
                with self.subTest(theme=theme, control=control):
                    self.assertGreaterEqual(ratio, 3.0)

    def test_cyberpunk_bread_and_leek_draw_a_visible_focus_ring_on_every_kind_of_control(self):
        """#4568: the raised button edge replaced Bootstrap's glow, and nothing else drew a ring."""
        for theme in ("cyberpunk", "bread", "leek"):
            rings = {**self.data["polish"][theme]["focus"], "nav menu button": self.data["menuButtonRing"][theme]}
            self.assertEqual(14, len(rings))
            for control, ratio in rings.items():
                # On the bar and its menus, the themes' half-transparent glow tint is only 3.05:1 at worst.
                minimum = 4.5 if control.startswith("nav ") else 3.0
                with self.subTest(theme=theme, control=control):
                    self.assertGreaterEqual(ratio, minimum)

    def test_cyberpunk_bread_and_leek_rings_show_inside_every_kind_of_alert(self):
        """#4568: most alerts keep Bootstrap's pale fill in Cyberpunk, where the light ring is about 1.1:1."""
        for theme in ("cyberpunk", "bread", "leek"):
            rings = self.data["alertRings"][theme]
            self.assertEqual({"info", "success", "danger", "warning"}, set(rings))
            for kind, ratio in rings.items():
                with self.subTest(theme=theme, alert=kind):
                    self.assertGreaterEqual(ratio, 3.0)

    def test_pc98_menu_bar_rings_reach_3_to_1_on_both_sides(self):
        """#4592: the ring of the active tab was 1.27:1 (Light) and 2.0:1 (Dark) on the bar, like the Dark theme button."""
        for theme in ("pc98", "pc98-dark"):
            bar = self.data["pc98Rings"][theme]["bar"]
            self.assertIn("nav-link-setup active", bar)
            self.assertGreaterEqual(len(bar), 15)
            for control, ring in bar.items():
                with self.subTest(theme=theme, control=control):
                    self.assertGreaterEqual(ring["width"], 3)
                    # Closer than this, the ring touches the navy tab instead: 1.4:1 in Light.
                    self.assertGreaterEqual(ring["gap"], 2)
                    for side in ("page", "inside", "outside"):
                        self.assertGreaterEqual(ring[side], 3.0, side)

    def test_pc98_skip_link_ring_shows_on_the_page_and_on_the_navbar_under_it(self):
        """#4592: it was 1.27:1 (Light) and 1:1 (Dark) on the page. The link opens on top of the navbar.

        In PC-98 Dark no single colour reaches 3:1 on both the black page and the cyan bar. Two colours that differ by
        9:1 or more, each at least 2 px wide, leave one that reaches 3:1 on any solid colour (WCAG technique C40).
        """
        for theme in ("pc98", "pc98-dark"):
            ring = self.data["pc98Rings"][theme]["skip"]
            with self.subTest(theme=theme):
                self.assertGreaterEqual(ring["width"], 3)
                self.assertGreaterEqual(ring["page"], 3.0)
                self.assertGreaterEqual(ring["inside"], 9.0)
                self.assertGreaterEqual(ring["outside"], 9.0)
                self.assertGreaterEqual(ring["collarBeyond"], 2)
                self.assertGreaterEqual(ring["onNavbar"], 3.0)

    def test_cyberpunk_alert_close_mark_is_the_bootstrap_mark_in_white(self):
        """A broken icon address would draw no mark at all, and its color would still look right (#4592)."""
        icon = re.compile(r"--bs-btn-close-bg:\s*(url\([^)]*\))")
        black, = icon.findall((STATIC / "vendor/bootstrap-5.3.0/bootstrap.min.css").read_text(encoding="utf-8"))
        white, = icon.findall((STATIC / "index.html").read_text(encoding="utf-8"))
        self.assertEqual(black.replace("fill='%23000'", "fill='%23fff'"), white)
        self.assertNotEqual(black, white)

    def test_cyberpunk_alerts_are_dark_and_readable(self):
        """#4592: seven of the eight kinds kept Bootstrap's pale fill, where muted text was about 2:1."""
        alerts = self.data["cyberAlerts"]
        self.assertEqual(8, len(alerts))
        for kind, row in alerts.items():
            with self.subTest(alert=kind):
                self.assertLess(row["fillOnCard"], 1.5, row["fill"])
                self.assertLess(row["border"], 3.0, "a pale border around a dark alert")
                self.assertGreaterEqual(row["text"], 4.5)
                self.assertGreaterEqual(row["close"], 3.0)
                # Computed outline colors do not include the filter applied when painting.
                self.assertEqual(row["closeFilter"], "none")
                self.assertGreaterEqual(row["ring"], 4.5)
        # The status kinds keep a tint of their own. The others share the neutral one.
        self.assertEqual(5, len({row["fill"] for row in alerts.values()}))

    def test_dataset_builder_buttons_keep_whole_words_on_a_phone(self):
        """#4010: the rows did not wrap, so 390 px squeezed Cancel to 44 px and split its word."""
        self.assertEqual({"en", "es-419"}, set(self.chk390["dataset"]))
        for locale, page in self.chk390["dataset"].items():
            self.assertEqual(390, page["windowWidth"])
            self.assertEqual(9, len(page["buttons"]))
            with self.subTest(locale=locale, check="no sideways scrolling"):
                self.assertLessEqual(page["pageWidth"], page["visibleWidth"])
            for button in page["buttons"]:
                with self.subTest(locale=locale, button=button["label"]):
                    self.assertEqual([], button["splitWords"])
                    self.assertGreaterEqual(button["height"], 44)
                    self.assertLessEqual(button["right"], page["formRight"] + 0.5)

    def test_dataset_builder_toolbar_stays_on_one_row_on_a_desktop(self):
        """#4010: letting the rows wrap must not move the desktop toolbar."""
        for locale, page in self.data["dataset"].items():
            with self.subTest(locale=locale):
                toolbar = page["buttons"][2:8]
                self.assertEqual(1, len({button["top"] for button in toolbar}))
                # Generate Pending, Regen All and Cancel end at the right edge of the form.
                self.assertAlmostEqual(page["formRight"], toolbar[-1]["right"], delta=1)

    def test_light_status_inks_and_links_meet_aa_on_white_and_on_panels(self):
        """Bootstrap's cyan, red, green and blue were 1.9:1 to 4.3:1 on Light's grey panels."""
        for theme in ("light", "pc98", "pc98-dark"):
            inks = self.data["polish"][theme]["inks"]
            self.assertEqual(12, len(inks))
            for name, ratio in inks.items():
                with self.subTest(theme=theme, ink=name):
                    self.assertGreaterEqual(ratio, 4.5)

    def test_light_unticked_boxes_and_switches_have_a_visible_outline(self):
        """Bootstrap draws the outline at 1.3:1 and the switch knob at 1.8:1 on white."""
        boxes = self.data["polish"]["light"]["boxes"]
        self.assertEqual({"checkbox border", "switch border", "switch knob"}, set(boxes))
        for part, ratio in boxes.items():
            with self.subTest(part=part):
                self.assertGreaterEqual(ratio, 3.0)

    def test_navbar_status_icons_and_pc98_dividers_are_visible(self):
        """Light's icons were card grey on the dark bar; PC-98 Dark's dividers were black on black."""
        for theme in ("light", "pc98", "pc98-dark"):
            row = self.data["polish"][theme]
            self.assertEqual(4, len(row["statusIcons"]))
            for index, ratio in enumerate(row["statusIcons"]):
                with self.subTest(theme=theme, icon=index):
                    self.assertGreaterEqual(ratio, 3.0)
        for theme in ("pc98", "pc98-dark"):
            dividers = self.data["polish"][theme]["statusDividers"]
            self.assertEqual(3, len(dividers))
            for index, ratio in enumerate(dividers):
                with self.subTest(theme=theme, divider=index):
                    self.assertGreaterEqual(ratio, 3.0)

    def test_light_and_pc98_disabled_buttons_keep_a_readable_label(self):
        """WCAG exempts disabled controls. These themes still keep their labels at 3:1."""
        for theme in ("light", "pc98", "pc98-dark"):
            off = self.data["polish"][theme]["off"]
            self.assertEqual(25, len(off))
            for name, ratio in off.items():
                with self.subTest(theme=theme, button=name):
                    self.assertGreaterEqual(ratio, 3.0)

    def test_light_and_pc98_read_only_and_disabled_fields_meet_aa(self):
        """People read and copy read-only text, so PC-98 must not paint it in the disabled ink."""
        for theme in ("light", "pc98", "pc98-dark"):
            fields = self.data["polish"][theme]["fields"]
            self.assertEqual({"read-only", "disabled", "disabled select", "disabled checkbox label"}, set(fields))
            for name, ratio in fields.items():
                with self.subTest(theme=theme, field=name):
                    self.assertGreaterEqual(ratio, 4.5)

    def test_pc98_disabled_boxes_keep_the_palette_and_a_visible_tick(self):
        """Bootstrap fades a disabled box to 50%, and plain boxes drew a white tick on grey."""
        for theme in ("pc98", "pc98-dark"):
            row = self.data["polish"][theme]
            with self.subTest(theme=theme, box="unticked"):
                self.assertEqual({"opacity": "1", "bg": row["face"]}, row["offBox"])
            self.assertEqual({"Bootstrap box", "plain box"}, set(row["ticks"]))
            for name, ratio in row["ticks"].items():
                with self.subTest(theme=theme, box=name):
                    self.assertGreaterEqual(ratio, 4.5)

    def test_selected_report_muted_text_meets_aa_in_every_theme(self):
        """The selected report's date line was 75% white on blue, 3.2:1."""
        self.assertEqual(set(EXPECTED_THEMES), set(self.data["polish"]))
        for theme, row in self.data["polish"].items():
            with self.subTest(theme=theme):
                self.assertGreaterEqual(row["activeReportMuted"], 4.5)


if __name__ == "__main__":
    unittest.main()
