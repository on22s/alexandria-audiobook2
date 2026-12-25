/* Alexandria-native tactile UI micro-interactions pack (#4188).
 *
 * Progressive enhancement layer wired strictly via delegated event listeners,
 * a lightweight visibility-aware MutationObserver (paused on document.hidden
 * and html.pa-hidden), and the public window.AlexandriaMicro API.
 *
 * Design guarantees:
 *   - Zero external URLs, zero build step, zero third-party dependencies.
 *   - Zero layout shift (CLS = 0): compositor-only transforms and fixed slots.
 *   - Zero idle CPU: zero polling timers, zero running animations when idle.
 *   - Preserves original DOM textContent/aria-label on rolling counters,
 *     preserves .spinner-border/.fa-spinner selector contracts, and leaves
 *     PC-98 Light/Dark native controls untouched.
 *   - Skips #chunks-table-body bulk rows to protect large-book performance.
 */
(() => {
    'use strict';

    const SVG_NS = 'http://www.w3.org/2000/svg';
    const THEMES = [
        'light',
        'night',
        'super-night',
        'leek',
        'bread',
        'cyberpunk',
        'pc98',
        'pc98-dark',
    ];

    const N_SPIRES = 112;
    const SVG_W = 448;
    const AXIS_Y = 26.5;
    const MAX_UP = 21.5;
    const MAX_DN = 15.5;
    const DEFAULT_DURATION = 42.0;

    const PHRASES = [
        { start: 0.03, end: 0.22, energy: 0.82 },
        { start: 0.26, end: 0.51, energy: 0.94 },
        { start: 0.55, end: 0.79, energy: 1.00 },
        { start: 0.83, end: 0.95, energy: 0.68 },
    ];

    const SPARK_VECTORS = [
        [-36, -14], [-26, -22], [-12, -24], [6, -24],
        [24, -20], [38, -12], [42, 4], [30, 18],
        [10, 22], [-14, 22], [-32, 16], [-42, 2],
    ];

    const COUNTER_SELECTOR = [
        '#script-progress-value',
        '#preparer-progress-value',
        '#vl-progress-value',
        '#lora-progress-value',
        '#full-progress-value',
        '#voices-ready-count',
        '#casting-summary',
        '#editor-chapter-summary',
        '#script-batch-selected-count',
        '.tp-wrap .tp-value',
        '[data-ax-odometer]',
    ].join(',');

    const SEGMENTED_SELECTOR = [
        '.btn-group[role="group"]',
        '.editor-drawer-tabs',
        '.settings-categories',
        '[data-ax-segmented]',
    ].join(',');

    const SCRUBBER_AUDIO_SELECTOR = [
        '#design-preview-audio',
        '#pronunciation-player',
        '#main-audio',
        '#clone-cleanup-original',
        '#clone-cleanup-candidate',
        '.voice-card audio',
        '#casting-tab audio',
        '#training-tab audio',
        '#designer-tab audio',
        '[data-ax-scrubber="true"]',
    ].join(',');

    const PROGRESS_BAR_SELECTOR = '.tp[role="progressbar"], .tp[id$="-progress-bar"], #casting-review-progress';
    const DROP_INPUT_SELECTOR = '[type="file"]:not([hidden])';

    const state = {
        initialized: false,
        paused: false,
        scrubberSeq: 0,
        lastTheme: '',
        rafSync: 0,
        rootObserver: null,
        mainObserver: null,
        scrubberMap: new WeakMap(),
        odoMirrorMap: new WeakMap(),
        jobStateMap: new WeakMap(),
        segActiveMap: new WeakMap(),
        numberValMap: new WeakMap(),
        dragDepthMap: new WeakMap(),
        confirmTimerMap: new WeakMap(),
        burstTimerSet: new Set(),
    };

    function getThemeKey() {
        const root = document.documentElement;
        if (!root) {
            return 'light';
        }
        const key = (root.dataset && root.dataset.theme) ? root.dataset.theme : 'light';
        return THEMES.includes(key) ? key : 'light';
    }

    function isPc98Theme() {
        return getThemeKey().startsWith('pc98');
    }

    function isReducedMotion() {
        const root = document.documentElement;
        if (root && root.dataset && root.dataset.reducedMotion === 'true') {
            return true;
        }
        try {
            return Boolean(window.matchMedia && window.matchMedia('(prefers-reduced-motion: reduce)').matches);
        } catch (err) {
            return false;
        }
    }

    function isPageHidden() {
        const root = document.documentElement;
        if (document.hidden) {
            return true;
        }
        if (root && root.matches && root.matches('.pa-hidden')) {
            return true;
        }
        return false;
    }

    function addClass(el, cls) {
        if (el && el.classList && !el.classList.contains(cls)) {
            el.classList.add(cls);
        }
    }

    function removeClass(el, cls) {
        if (el && el.classList && el.classList.contains(cls)) {
            el.classList.remove(cls);
        }
    }

    function toggleClass(el, cls, on) {
        if (on) {
            addClass(el, cls);
        } else {
            removeClass(el, cls);
        }
    }

    function restartAnimClass(el, className, durationMs) {
        if (!el || !el.classList || isReducedMotion() || isPageHidden()) {
            return;
        }
        el.classList.remove(className);
        void el.offsetWidth;
        el.classList.add(className);
        if (durationMs > 0) {
            const prevTimer = el._axAnimTimer;
            if (prevTimer) {
                clearTimeout(prevTimer);
            }
            el._axAnimTimer = setTimeout(() => {
                el.classList.remove(className);
                el._axAnimTimer = 0;
            }, durationMs);
        }
    }

    function svgEl(tag, attrs) {
        const node = document.createElementNS(SVG_NS, tag);
        if (attrs) {
            for (const key of Object.keys(attrs)) {
                node.setAttribute(key, String(attrs[key]));
            }
        }
        return node;
    }

    function hashString(str) {
        let h = 2166136261;
        const text = String(str || '');
        for (let i = 0; i < text.length; i++) {
            h ^= text.charCodeAt(i);
            h = Math.imul(h, 16777619);
        }
        return (h >>> 0) / 4294967295;
    }

    function buildSpeechEnvelope(seedText, customPeaks) {
        const out = [];
        if (Array.isArray(customPeaks) && customPeaks.length > 0) {
            for (let i = 0; i < N_SPIRES; i++) {
                const idx = Math.min(customPeaks.length - 1, Math.floor((i / N_SPIRES) * customPeaks.length));
                const raw = Number(customPeaks[idx]);
                const peak = Math.min(0.98, Math.max(0.05, Number.isFinite(raw) ? raw : 0.1));
                const rms = Math.min(peak * 0.78, Math.max(0.04, peak * 0.58));
                const hold = peak > 0.66 && (i % 3 === 0);
                out.push({ peak, rms, hold });
            }
            return out;
        }
        const phase = hashString(seedText) * 6.28318;
        for (let i = 0; i < N_SPIRES; i++) {
            const t = i / (N_SPIRES - 1);
            let env = 0.05;
            for (let pIdx = 0; pIdx < PHRASES.length; pIdx++) {
                const p = PHRASES[pIdx];
                if (t >= p.start && t <= p.end) {
                    const u = (t - p.start) / (p.end - p.start);
                    const attack = Math.min(1, u * 7);
                    const release = Math.min(1, (1 - u) * 5.5);
                    const syl = 0.52 + 0.48 * Math.pow(Math.abs(Math.sin(i * 0.68 + 0.4 + phase * 0.2)), 0.72);
                    const wordDip = 0.74 + 0.26 * Math.cos(i * 0.29 - 0.8 + phase * 0.15);
                    env = Math.max(env, p.energy * attack * release * syl * wordDip);
                }
            }
            const hash = Math.abs(Math.sin(i * 12.9898 + 4.1414 + phase) * 43758.5453) % 1;
            const plosive = (env > 0.25 && hash > 0.78) ? 0.26 * (hash - 0.75) * 4 : 0;
            const peak = Math.min(0.98, Math.max(0.05, env * (0.86 + 0.22 * hash) + plosive));
            const rms = Math.min(peak * 0.76, Math.max(0.04, peak * (0.48 + 0.24 * Math.sin(i * 0.9 + 1.2 + phase * 0.1))));
            const hold = (env > 0.42 && peak > 0.66 && (i % 3 === 0 || plosive > 0.12));
            out.push({ peak, rms, hold });
        }
        return out;
    }

    function buildWaveformPathStrings(wfData) {
        let dPeak = '';
        let dRms = '';
        let dDots = '';
        for (let i = 0; i < wfData.length; i++) {
            const item = wfData[i];
            const x = i * 4 + 1;
            const pUp = Math.max(1, Math.round(item.peak * MAX_UP));
            const pDn = Math.max(1, Math.round(item.peak * MAX_DN));
            const rUp = Math.max(1, Math.round(item.rms * MAX_UP));
            const rDn = Math.max(1, Math.round(item.rms * MAX_DN));

            const yP = Math.round(AXIS_Y - pUp);
            const hP = pUp + pDn;
            dPeak += 'M' + x + ',' + yP + 'h2v' + hP + 'h-2z';

            const yR = Math.round(AXIS_Y - rUp);
            const hR = rUp + rDn;
            dRms += 'M' + x + ',' + yR + 'h2v' + hR + 'h-2z';

            if (item.hold) {
                const yDot = Math.max(1, yP - 3);
                dDots += 'M' + x + ',' + yDot + 'h2v2h-2z';
            }
        }
        return { dPeak, dRms, dDots };
    }

    function formatTimecode(sec, maxDur) {
        const cap = Number.isFinite(maxDur) && maxDur > 0 ? maxDur : DEFAULT_DURATION;
        const clamped = Math.max(0, Math.min(cap, Number.isFinite(sec) ? sec : 0));
        const mins = Math.floor(clamped / 60);
        const rem = clamped - mins * 60;
        const whole = Math.floor(rem);
        const tenth = Math.floor((rem - whole) * 10);
        return String(mins).padStart(2, '0') + ':' + String(whole).padStart(2, '0') + '.' + String(tenth);
    }

    function formatRulerTick(sec) {
        const whole = Math.max(0, Math.round(sec));
        if (whole >= 60) {
            const m = Math.floor(whole / 60);
            const s = whole % 60;
            return String(m) + ':' + String(s).padStart(2, '0');
        }
        return String(whole).padStart(2, '0') + 's';
    }

    function resolveAudioLabel(audioEl) {
        if (!audioEl) {
            return '';
        }
        const direct = audioEl.getAttribute('aria-label') || audioEl.getAttribute('title');
        if (direct) {
            return direct;
        }
        const labelledBy = audioEl.getAttribute('aria-labelledby');
        if (labelledBy && typeof document.getElementById === 'function') {
            const parts = [];
            const ids = labelledBy.trim().split(/\s+/);
            for (let i = 0; i < ids.length; i++) {
                const ref = ids[i] ? document.getElementById(ids[i]) : null;
                if (ref && ref.textContent && ref.textContent.trim()) {
                    parts.push(ref.textContent.trim());
                }
            }
            if (parts.length > 0) {
                return parts.join(' ');
            }
        }
        const id = audioEl.id;
        if (id) {
            const safeId = (typeof CSS !== 'undefined' && typeof CSS.escape === 'function')
                ? CSS.escape(id)
                : id.replace(/["\\]/g, '\\$&');
            const lbl = document.querySelector('[for="' + safeId + '"]');
            if (lbl && lbl.textContent && lbl.textContent.trim()) {
                return lbl.textContent.trim();
            }
        }
        const prev = audioEl.previousElementSibling;
        if (prev && prev.nodeType === 1) {
            const tag = String(prev.tagName || '').toLowerCase();
            if ((tag === 'label' || /^h[1-6]$/.test(tag)) && prev.textContent && prev.textContent.trim()) {
                return prev.textContent.trim();
            }
        }
        if (typeof window.t === 'function') {
            return window.t('home.workspace.stage.audio', 'Audio');
        }
        return '';
    }

    function volLevelFromAudio(audioEl) {
        if (!audioEl || audioEl.muted || audioEl.volume <= 0.01) {
            return 0;
        }
        if (audioEl.volume <= 0.45) {
            return 1;
        }
        if (audioEl.volume <= 0.85) {
            return 2;
        }
        return 3;
    }

    function createPlayPauseSvg() {
        const svg = svgEl('svg', { class: 'axIco', viewBox: '0 0 24 24', 'aria-hidden': 'true' });
        const tri = svgEl('polygon', { class: 'axPlayTri', points: '7,5 20,12 7,19', fill: 'currentColor' });
        const bars = svgEl('g', { class: 'axPauseBars', fill: 'currentColor' });
        bars.appendChild(svgEl('rect', { x: '6', y: '5', width: '4.5', height: '14', rx: '1' }));
        bars.appendChild(svgEl('rect', { x: '13.5', y: '5', width: '4.5', height: '14', rx: '1' }));
        svg.appendChild(tri);
        svg.appendChild(bars);
        return svg;
    }

    function createVolumeSvg() {
        const svg = svgEl('svg', {
            viewBox: '0 0 24 24',
            'aria-hidden': 'true',
        });
        svg.classList.add('axIco', 'axVolSvg');
        svg.appendChild(svgEl('polygon', { class: 'axVolBody', points: '4,9 8,9 13,5 13,19 8,15 4,15' }));
        const a1 = svgEl('path', { d: 'M16 9.5a3.5 3.5 0 0 1 0 5' });
        a1.classList.add('axVolArc', 'axVolArc1');
        const a2 = svgEl('path', { d: 'M18.5 7a7 7 0 0 1 0 10' });
        a2.classList.add('axVolArc', 'axVolArc2');
        const a3 = svgEl('path', { d: 'M21 4.5a10.5 10.5 0 0 1 0 15' });
        a3.classList.add('axVolArc', 'axVolArc3');
        const slash = svgEl('line', { class: 'axVolSlash', x1: '4', y1: '4', x2: '20', y2: '20' });
        svg.appendChild(a1);
        svg.appendChild(a2);
        svg.appendChild(a3);
        svg.appendChild(slash);
        return svg;
    }

    function upgradeAudio(audioEl, opts) {
        if (!audioEl || audioEl.nodeType !== 1 || String(audioEl.tagName || '').toLowerCase() !== 'audio') {
            return null;
        }
        if (state.scrubberMap.has(audioEl)) {
            const existing = state.scrubberMap.get(audioEl);
            existing.syncVisibility();
            existing.updateUI();
            return existing;
        }
        if (audioEl.closest && audioEl.closest('#chunks-table-body')) {
            if (!opts || opts.force !== true) {
                return null;
            }
        }
        if (!audioEl.parentNode) {
            return null;
        }

        const seq = ++state.scrubberSeq;
        const clipId = 'axWfClip' + seq;
        const seedText = (opts && opts.seed) || audioEl.currentSrc || audioEl.getAttribute('src') || audioEl.id || String(seq);
        const wfData = buildSpeechEnvelope(seedText, opts && opts.peaks);
        const paths = buildWaveformPathStrings(wfData);

        const wrap = document.createElement('div');
        wrap.className = 'axScrubberWrap';
        wrap.dataset.axScrubberHost = String(seq);

        const bar = document.createElement('div');
        bar.className = 'axScrubberBar';

        const playBtn = document.createElement('button');
        playBtn.type = 'button';
        playBtn.classList.add('axScrubberBtn', 'axScrubberBtnPrimary', 'axPlayMorph');
        playBtn.setAttribute('aria-pressed', 'false');
        const audioLabel = resolveAudioLabel(audioEl);
        if (audioLabel) {
            playBtn.setAttribute('aria-label', audioLabel);
        }
        playBtn.appendChild(createPlayPauseSvg());

        const eq = document.createElement('span');
        eq.className = 'axAuditionEq';
        eq.setAttribute('aria-hidden', 'true');
        for (let i = 0; i < 6; i++) {
            eq.appendChild(document.createElement('i'));
        }

        const volBtn = document.createElement('button');
        volBtn.type = 'button';
        volBtn.classList.add('axScrubberBtn', 'axVolBtn');
        volBtn.dataset.axVol = String(volLevelFromAudio(audioEl));
        const volPct = document.createElement('span');
        volPct.textContent = audioEl.muted ? '0%' : String(Math.round((audioEl.volume ?? 1) * 100)) + '%';
        volBtn.appendChild(createVolumeSvg());
        volBtn.appendChild(volPct);

        bar.appendChild(playBtn);
        bar.appendChild(eq);
        bar.appendChild(volBtn);

        const chassis = document.createElement('div');
        chassis.className = 'axScrubberChassis';

        const stage = document.createElement('div');
        stage.className = 'axScrubberStage';
        stage.setAttribute('role', 'slider');
        stage.setAttribute('tabindex', '0');
        stage.setAttribute('aria-valuemin', '0');
        stage.setAttribute('aria-valuemax', '100');
        stage.setAttribute('aria-valuenow', '0');
        if (audioLabel) {
            stage.setAttribute('aria-label', audioLabel);
        }

        const well = document.createElement('div');
        well.className = 'axScrubberWell';

        const svg = svgEl('svg', {
            class: 'axScrubberSvg',
            viewBox: '0 0 448 46',
            preserveAspectRatio: 'none',
            'aria-hidden': 'true',
        });

        const defs = svgEl('defs');
        const clipPath = svgEl('clipPath', { id: clipId });
        const clipRect = svgEl('rect', { x: '0', y: '0', width: '0', height: '46' });
        clipPath.appendChild(clipRect);
        defs.appendChild(clipPath);
        svg.appendChild(defs);

        const axis = svgEl('line', { class: 'axWfAxis', x1: '0', y1: '26.5', x2: '448', y2: '26.5' });
        svg.appendChild(axis);

        const ticksG = svgEl('g', { class: 'axWfTicks' });
        for (let pIdx = 1; pIdx < PHRASES.length; pIdx++) {
            const px = Math.round(PHRASES[pIdx].start * SVG_W) + 0.5;
            ticksG.appendChild(svgEl('line', { x1: px, y1: '4', x2: px, y2: '42' }));
        }
        svg.appendChild(ticksG);

        const unplayedPeak = svgEl('path', { class: 'axWfUnplayedPeak', d: paths.dPeak });
        const unplayedRms = svgEl('path', { class: 'axWfUnplayedRms', d: paths.dRms });
        svg.appendChild(unplayedPeak);
        svg.appendChild(unplayedRms);

        const playedGroup = svgEl('g');
        playedGroup.style.clipPath = 'url(#' + clipId + ')';
        const playedPeak = svgEl('path', { class: 'axWfPlayedPeak', d: paths.dPeak });
        const playedRms = svgEl('path', { class: 'axWfPlayedRms', d: paths.dRms });
        const peakDots = svgEl('path', { class: 'axWfPeakDots', d: paths.dDots });
        playedGroup.appendChild(playedPeak);
        playedGroup.appendChild(playedRms);
        playedGroup.appendChild(peakDots);
        svg.appendChild(playedGroup);

        const bloom = svgEl('rect', { class: 'axWfBloom', x: '0', y: '1', width: '9', height: '44' });
        const activeSpire = svgEl('rect', { class: 'axWfActiveSpire', x: '1', y: '14', width: '2', height: '18' });
        svg.appendChild(bloom);
        svg.appendChild(activeSpire);

        const ghostGroup = svgEl('g', { class: 'axGhostGroup', transform: 'translate(0, 0)' });
        ghostGroup.appendChild(svgEl('line', { class: 'axGhostLine', x1: '0.5', y1: '0', x2: '0.5', y2: '46' }));
        svg.appendChild(ghostGroup);

        const carriage = svgEl('g', { transform: 'translate(0, 0)' });
        const retTop = svgEl('polygon', { class: 'axWfReticle', points: '0.5,0 4.5,3.5 0.5,7 -3.5,3.5' });
        const needle = svgEl('line', { class: 'axWfNeedle', x1: '0.5', y1: '6', x2: '0.5', y2: '40' });
        const retBot = svgEl('polygon', { class: 'axWfReticle', points: '0.5,39 4.5,42.5 0.5,46 -3.5,42.5' });
        carriage.appendChild(retTop);
        carriage.appendChild(needle);
        carriage.appendChild(retBot);
        svg.appendChild(carriage);

        const tip = document.createElement('span');
        tip.className = 'axScrubTip';
        tip.setAttribute('aria-hidden', 'true');
        tip.textContent = '00:00.0';

        well.appendChild(svg);
        well.appendChild(tip);

        const ruler = document.createElement('div');
        ruler.className = 'axScrubberRuler';
        ruler.setAttribute('aria-hidden', 'true');
        const tickSpans = [];
        for (let i = 0; i < 5; i++) {
            const sp = document.createElement('span');
            tickSpans.push(sp);
            ruler.appendChild(sp);
        }

        stage.appendChild(well);
        stage.appendChild(ruler);

        const bay = document.createElement('div');
        bay.className = 'axScrubberBay';
        bay.setAttribute('aria-hidden', 'true');

        const bayStatus = document.createElement('span');
        bayStatus.className = 'axBayStatus';
        const bayLed = document.createElement('i');
        bayLed.className = 'axBayLed';
        const bayMode = document.createElement('span');
        bayMode.className = 'axBayMode';
        bayStatus.appendChild(bayLed);
        bayStatus.appendChild(bayMode);

        const bayCur = document.createElement('span');
        bayCur.className = 'axBayCur';
        bayCur.textContent = '00:00.0';

        const bayTot = document.createElement('span');
        bayTot.className = 'axBayTot';
        bayTot.textContent = '-36.0';

        bay.appendChild(bayStatus);
        bay.appendChild(bayCur);
        bay.appendChild(bayTot);

        chassis.appendChild(stage);
        chassis.appendChild(bay);

        wrap.appendChild(bar);
        wrap.appendChild(chassis);

        audioEl.classList.add('axAudioNative');
        audioEl.setAttribute('tabindex', '-1');
        audioEl.setAttribute('aria-hidden', 'true');
        audioEl.inert = true;
        audioEl.dataset.axScrubber = 'upgraded';
        audioEl.parentNode.insertBefore(wrap, audioEl.nextSibling);

        let dragging = false;
        let lastPos = 0;

        function getDuration() {
            const d = Number(audioEl.duration);
            if (Number.isFinite(d) && d > 0) {
                return d;
            }
            return DEFAULT_DURATION;
        }

        function updateRuler() {
            const dur = getDuration();
            for (let i = 0; i < tickSpans.length; i++) {
                tickSpans[i].textContent = formatRulerTick((dur * i) / 4);
            }
        }

        function syncVisibility() {
            const isHidden = Boolean(audioEl.hidden)
                || (audioEl.style && audioEl.style.display === 'none')
                || Boolean(audioEl.classList && audioEl.classList.contains('d-none'));
            wrap.hidden = isHidden;
        }

        function updateVolumeUI() {
            const lvl = volLevelFromAudio(audioEl);
            volBtn.dataset.axVol = String(lvl);
            volPct.textContent = (lvl === 0) ? '0%' : String(Math.round((audioEl.volume ?? 1) * 100)) + '%';
        }

        function updateUI(forcePos) {
            const dur = getDuration();
            const hasRealDur = Number.isFinite(Number(audioEl.duration)) && audioEl.duration > 0;
            const pos = (typeof forcePos === 'number' && Number.isFinite(forcePos))
                ? Math.max(0, Math.min(1, forcePos))
                : (hasRealDur ? Math.max(0, Math.min(1, (audioEl.currentTime || 0) / dur)) : lastPos);
            lastPos = pos;

            const spireIdx = Math.min(N_SPIRES - 1, Math.max(0, Math.round(pos * (N_SPIRES - 1))));
            const svgX = isPc98Theme() ? (spireIdx * 4 + 2) : Number((pos * SVG_W).toFixed(1));

            clipRect.setAttribute('width', String(svgX));
            carriage.setAttribute('transform', 'translate(' + svgX + ', 0)');
            bloom.setAttribute('x', String(Math.max(0, svgX - 4.5)));

            const sp = wfData[spireIdx];
            const spX = spireIdx * 4 + 1;
            const spUp = Math.max(2, Math.round(sp.peak * MAX_UP));
            const spDn = Math.max(2, Math.round(sp.peak * MAX_DN));
            activeSpire.setAttribute('x', String(spX));
            activeSpire.setAttribute('y', String(Math.round(AXIS_Y - spUp)));
            activeSpire.setAttribute('height', String(spUp + spDn));

            const curSec = pos * dur;
            const timeText = formatTimecode(curSec, dur);
            bayCur.textContent = timeText;
            const db = sp.peak <= 0.06 ? -36.0 : (20 * Math.log10(sp.peak) - 1.2);
            bayTot.textContent = db.toFixed(1);

            const playing = !audioEl.paused && !audioEl.ended;
            wrap.classList.toggle('axPlaying', playing);
            playBtn.setAttribute('aria-pressed', String(playing));

            if (document.activeElement !== stage) {
                stage.setAttribute('aria-valuenow', String(Math.round(pos * 100)));
                stage.setAttribute('aria-valuetext', timeText + ' / ' + formatTimecode(dur, dur));
            }
        }

        function seekToFraction(frac) {
            const clamped = Math.max(0, Math.min(1, frac));
            const d = Number(audioEl.duration);
            if (Number.isFinite(d) && d > 0) {
                audioEl.currentTime = clamped * d;
            }
            lastPos = clamped;
            const dur = getDuration();
            const curText = formatTimecode(clamped * dur, dur);
            stage.setAttribute('aria-valuenow', String(Math.round(clamped * 100)));
            stage.setAttribute('aria-valuetext', curText + ' / ' + formatTimecode(dur, dur));
            updateUI(clamped);
        }

        function setHoverFraction(frac) {
            if (frac === null || frac === undefined) {
                stage.classList.remove('axHovering');
                return;
            }
            const clamped = Math.max(0, Math.min(1, frac));
            const svgX = Math.round(clamped * SVG_W);
            ghostGroup.setAttribute('transform', 'translate(' + svgX + ', 0)');
            tip.textContent = formatTimecode(clamped * getDuration(), getDuration());
            const width = stage.clientWidth || 320;
            const tipW = 54;
            const safeX = Math.max(4, Math.min(width - tipW - 4, clamped * width - tipW / 2));
            tip.style.setProperty('--axtipx', Math.round(safeX) + 'px');
            stage.classList.add('axHovering');
        }

        function fracFromClientX(clientX) {
            const rect = stage.getBoundingClientRect();
            return Math.max(0, Math.min(1, (clientX - rect.left) / Math.max(1, rect.width)));
        }

        playBtn.addEventListener('click', () => {
            if (audioEl.paused || audioEl.ended) {
                const promise = audioEl.play ? audioEl.play() : null;
                if (promise && typeof promise.catch === 'function') {
                    promise.catch(() => {});
                }
            } else if (audioEl.pause) {
                audioEl.pause();
            }
            updateUI();
        });

        volBtn.addEventListener('click', () => {
            const steps = [0, 0.35, 0.75, 1.0];
            const cur = volLevelFromAudio(audioEl);
            const next = (cur + 1) % steps.length;
            if (next === 0) {
                audioEl.muted = true;
            } else {
                audioEl.muted = false;
                audioEl.volume = steps[next];
            }
            updateVolumeUI();
            if (next > 0) {
                restartAnimClass(volBtn, 'axVolBounce', 360);
            }
        });

        const onDragMove = (event) => {
            if (!dragging) {
                return;
            }
            const f = fracFromClientX(event.clientX);
            seekToFraction(f);
            setHoverFraction(f);
        };

        const onDragEnd = () => {
            if (!dragging) {
                return;
            }
            dragging = false;
            if (typeof window.removeEventListener === 'function') {
                window.removeEventListener('pointermove', onDragMove);
                window.removeEventListener('pointerup', onDragEnd);
                window.removeEventListener('pointercancel', onDragEnd);
            }
        };

        stage.addEventListener('pointerdown', (event) => {
            if (!dragging && typeof window.addEventListener === 'function') {
                window.addEventListener('pointermove', onDragMove);
                window.addEventListener('pointerup', onDragEnd);
                window.addEventListener('pointercancel', onDragEnd);
            }
            dragging = true;
            const f = fracFromClientX(event.clientX);
            seekToFraction(f);
            setHoverFraction(f);
        });

        stage.addEventListener('pointermove', (event) => {
            const f = fracFromClientX(event.clientX);
            setHoverFraction(f);
            if (dragging) {
                seekToFraction(f);
            }
        });

        stage.addEventListener('pointerleave', () => {
            if (!dragging) {
                setHoverFraction(null);
            }
        });

        stage.addEventListener('keydown', (event) => {
            const key = String(event.key || '').toLowerCase();
            const dur = getDuration();
            const step = Math.min(0.05, 5 / Math.max(1, dur));
            const bigStep = Math.min(0.15, 10 / Math.max(1, dur));
            let nextFrac = null;
            if (key === 'arrowright' || key === 'arrowup') {
                nextFrac = lastPos + step;
            } else if (key === 'arrowleft' || key === 'arrowdown') {
                nextFrac = lastPos - step;
            } else if (key === 'pageup') {
                nextFrac = lastPos + bigStep;
            } else if (key === 'pagedown') {
                nextFrac = lastPos - bigStep;
            } else if (key === 'home') {
                nextFrac = 0;
            } else if (key === 'end') {
                nextFrac = 1;
            } else {
                return;
            }
            event.preventDefault();
            seekToFraction(nextFrac);
        });

        audioEl.addEventListener('loadedmetadata', () => {
            updateRuler();
            updateUI();
        });
        audioEl.addEventListener('durationchange', () => {
            updateRuler();
            updateUI();
        });
        audioEl.addEventListener('timeupdate', () => {
            if (!dragging) {
                updateUI();
            }
        });
        audioEl.addEventListener('play', () => {
            updateUI();
        });
        audioEl.addEventListener('pause', () => {
            updateUI();
        });
        audioEl.addEventListener('ended', () => {
            updateUI();
        });
        audioEl.addEventListener('volumechange', () => {
            updateVolumeUI();
        });

        const controller = {
            audio: audioEl,
            wrap,
            stage,
            playBtn,
            volBtn,
            wfData,
            updateUI,
            updateRuler,
            syncVisibility,
            seekToFraction,
            setHoverFraction,
        };

        state.scrubberMap.set(audioEl, controller);
        updateRuler();
        syncVisibility();
        updateVolumeUI();
        updateUI();
        return controller;
    }

    function renderOdometer(targetEl, rawText, opts) {
        if (!targetEl || targetEl.nodeType !== 1) {
            return false;
        }
        const options = opts || {};
        const text = String(rawText === undefined || rawText === null ? '' : rawText);
        const suffix = options.suffix ? String(options.suffix) : '';
        const hideLeadingZeros = Boolean(options.hideLeadingZeros);
        const pattern = text.replace(/\d/g, '#') + '|' + suffix;

        if (targetEl.dataset.axOdoPattern !== pattern) {
            targetEl.textContent = '';
            targetEl.dataset.axOdoPattern = pattern;
            for (let i = 0; i < text.length; i++) {
                const ch = text[i];
                if (ch >= '0' && ch <= '9') {
                    const col = document.createElement('span');
                    col.className = 'axOdoCol';
                    const val = document.createElement('span');
                    val.className = 'axOdoVal';
                    val.textContent = ch;
                    col.appendChild(val);
                    targetEl.appendChild(col);
                } else {
                    const sep = document.createElement('span');
                    sep.className = 'axOdoSep';
                    sep.textContent = ch;
                    targetEl.appendChild(sep);
                }
            }
            if (suffix) {
                const sf = document.createElement('span');
                sf.className = 'axOdoSep';
                sf.textContent = suffix;
                targetEl.appendChild(sf);
            }
        }

        const digits = text.replace(/\D/g, '');
        const cols = targetEl.querySelectorAll('.axOdoCol');
        let seenNonZero = false;
        for (let i = 0; i < cols.length; i++) {
            const d = digits[i] || '0';
            if (d !== '0' || i === cols.length - 1) {
                seenNonZero = true;
            }
            cols[i].style.visibility = (hideLeadingZeros && !seenNonZero) ? 'hidden' : 'visible';
            cols[i].style.setProperty('--axdigit', d);
            const valNode = cols[i].firstElementChild;
            if (valNode) {
                valNode.textContent = d;
            }
        }

        const spoken = hideLeadingZeros ? text.replace(/^0+(?=\d)/, '') : text;
        targetEl.setAttribute('aria-label', spoken + suffix);
        targetEl.classList.add('axOdoReadout');
        return true;
    }

    function isCounterTextEligible(el) {
        if (!el || el.nodeType !== 1) {
            return false;
        }
        if (el.children && el.children.length > 0) {
            return false;
        }
        const text = (el.textContent || '').trim();
        if (!text || text.length > 48) {
            return false;
        }
        const digits = text.match(/\d/g);
        if (!digits || digits.length === 0 || digits.length > 12) {
            return false;
        }
        return true;
    }

    function syncCounterMirror(sourceEl) {
        if (!sourceEl || sourceEl.nodeType !== 1 || !sourceEl.parentNode) {
            return;
        }
        if (sourceEl.classList.contains('axOdoMirror')) {
            return;
        }
        const eligible = isCounterTextEligible(sourceEl);
        let mirror = state.odoMirrorMap.get(sourceEl);

        if (!eligible) {
            if (mirror && !mirror.hidden) {
                mirror.hidden = true;
            }
            removeClass(sourceEl, 'axOdoSrc');
            return;
        }

        if (!mirror) {
            mirror = document.createElement('span');
            mirror.setAttribute('aria-hidden', 'true');
            mirror.dataset.axOdoMirror = '1';
            sourceEl.parentNode.insertBefore(mirror, sourceEl.nextSibling);
            state.odoMirrorMap.set(sourceEl, mirror);
        }

        const srcHidden = Boolean(sourceEl.hidden) || (sourceEl.style && sourceEl.style.display === 'none');
        if (srcHidden) {
            if (!mirror.hidden) {
                mirror.hidden = true;
            }
            removeClass(sourceEl, 'axOdoSrc');
            return;
        }

        const cleanedClasses = [];
        for (let i = 0; i < sourceEl.classList.length; i++) {
            const cls = sourceEl.classList[i];
            if (cls !== 'axOdoSrc') {
                cleanedClasses.push(cls);
            }
        }
        cleanedClasses.push('axOdoMirror');
        const nextClassName = cleanedClasses.join(' ');
        if (mirror.className !== nextClassName) {
            mirror.className = nextClassName;
        }
        if (mirror.hidden) {
            mirror.hidden = false;
        }

        const text = (sourceEl.textContent || '').trim();
        if (mirror.dataset.axLastText !== text) {
            mirror.dataset.axLastText = text;
            renderOdometer(mirror, text);
        }
        if (sourceEl.getAttribute('aria-label') !== text) {
            sourceEl.setAttribute('aria-label', text);
        }
        addClass(sourceEl, 'axOdoSrc');
    }

    function createLoader(kind, opts) {
        const mode = (kind === 'press' || kind === 'astrolabe') ? kind : 'vfd';
        const stage = document.createElement('span');
        stage.className = 'axLoaderStage';
        stage.dataset.axLoaderKind = mode;
        if (!opts || opts.ariaHidden !== false) {
            stage.setAttribute('aria-hidden', 'true');
        }

        if (mode === 'vfd') {
            const wrap = document.createElement('span');
            wrap.className = 'axLdVfd';
            for (let i = 0; i < 6; i++) {
                const col = document.createElement('span');
                col.className = 'axVfdCol';
                const bar = document.createElement('i');
                bar.className = 'axVfdBar';
                const dot = document.createElement('i');
                dot.className = 'axVfdDot';
                col.appendChild(bar);
                col.appendChild(dot);
                wrap.appendChild(col);
            }
            stage.appendChild(wrap);
            return stage;
        }

        if (mode === 'press') {
            const wrap = document.createElement('span');
            wrap.className = 'axLdPress';
            for (let i = 0; i < 15; i++) {
                wrap.appendChild(document.createElement('i'));
            }
            const head = document.createElement('span');
            head.className = 'axPressHead';
            wrap.appendChild(head);
            stage.appendChild(wrap);
            return stage;
        }

        const svg = svgEl('svg', { class: 'axAstroSvg', viewBox: '0 0 30 30', fill: 'none' });
        svg.appendChild(svgEl('circle', { class: 'axAstroRing', cx: '15', cy: '15', r: '12' }));
        svg.appendChild(svgEl('circle', { class: 'axAstroInner', cx: '15', cy: '15', r: '7.5' }));
        svg.appendChild(svgEl('path', {
            class: 'axAstroTicks',
            d: 'M15 2v3M15 25v3M2 15h3M25 15h3M6.2 6.2l1.8 1.8M22 22l1.8 1.8M23.8 6.2L22 8M8 22l-1.8 1.8',
        }));
        const hand = svgEl('g', { class: 'axAstroHand' });
        hand.appendChild(svgEl('polygon', { class: 'axAstroPin', points: '15,4.5 16.8,15 15,17.5 13.2,15' }));
        hand.appendChild(svgEl('line', { class: 'axAstroTail', x1: '15', y1: '15', x2: '15', y2: '23' }));
        svg.appendChild(hand);
        svg.appendChild(svgEl('circle', { class: 'axAstroHub', cx: '15', cy: '15', r: '1.8' }));
        stage.appendChild(svg);
        return stage;
    }

    function hydrateDeclarativeLoaders(root) {
        const scope = root || document;
        const nodes = scope.querySelectorAll('[data-ax-loader]');
        for (let i = 0; i < nodes.length; i++) {
            const host = nodes[i];
            if (host.dataset.axLoaderReady === '1') {
                continue;
            }
            const kind = host.dataset.axLoader || 'vfd';
            host.textContent = '';
            host.appendChild(createLoader(kind));
            host.dataset.axLoaderReady = '1';
        }
    }

    function triggerBurst(anchorEl) {
        if (!anchorEl || anchorEl.nodeType !== 1 || isReducedMotion() || isPageHidden()) {
            return false;
        }
        anchorEl.classList.add('axSparkAnchor');
        const old = anchorEl.querySelector('.axSparkLayer');
        if (old) {
            old.remove();
        }
        const layer = document.createElement('span');
        layer.className = 'axSparkLayer';
        layer.setAttribute('aria-hidden', 'true');
        for (let i = 0; i < SPARK_VECTORS.length; i++) {
            const spark = document.createElement('i');
            spark.className = 'axSpark';
            spark.style.setProperty('--axsx', SPARK_VECTORS[i][0] + 'px');
            spark.style.setProperty('--axsy', SPARK_VECTORS[i][1] + 'px');
            layer.appendChild(spark);
        }
        anchorEl.appendChild(layer);
        void layer.offsetWidth;
        layer.classList.add('axBurst');
        const timer = setTimeout(() => {
            state.burstTimerSet.delete(timer);
            if (layer.parentNode) {
                layer.remove();
            }
        }, 700);
        state.burstTimerSet.add(timer);
        return true;
    }

    function resolveJobState(barEl) {
        if (!barEl || barEl.nodeType !== 1) {
            return 'idle';
        }
        const wrap = barEl.closest ? barEl.closest('.tp-wrap') : null;
        if (wrap) {
            if (wrap.hidden || (wrap.style && wrap.style.display === 'none')) {
                return 'idle';
            }
        }
        if (barEl.hidden || (barEl.style && barEl.style.display === 'none')) {
            return 'idle';
        }
        const fill = barEl.querySelector ? barEl.querySelector('.tp-fill') : null;
        const tpState = barEl.dataset ? barEl.dataset.tpState : '';
        const now = Number(barEl.getAttribute('aria-valuenow'));

        if (tpState === 'failed' || (fill && fill.matches && fill.matches('.bg-danger'))) {
            return 'failed';
        }
        if (tpState === 'paused' || (fill && fill.matches && fill.matches('.bg-warning'))) {
            return 'paused';
        }
        if (tpState === 'done' || (fill && fill.matches && fill.matches('.bg-success'))) {
            return 'done';
        }
        if (tpState === 'running' || tpState === 'indeterminate' || (barEl.matches && barEl.matches('.tp-indeterminate'))) {
            return 'running';
        }
        if (Number.isFinite(now) && now >= 100) {
            return 'done';
        }
        if (Number.isFinite(now) && now > 0) {
            return 'running';
        }
        return 'idle';
    }

    function syncJobState(barEl) {
        if (!barEl || barEl.nodeType !== 1) {
            return 'idle';
        }
        const nextState = resolveJobState(barEl);
        const prevState = state.jobStateMap.get(barEl);
        const host = barEl.closest ? barEl.closest('.tp-wrap, [data-ax-job-card]') : null;

        if (host && host.classList) {
            addClass(host, 'axJobCard');
            toggleClass(host, 'axJobRunning', nextState === 'running');
            toggleClass(host, 'axJobComplete', nextState === 'done');
        }

        if (prevState === 'running' && nextState === 'done') {
            const anchor = (host && (host.querySelector('.axOdoMirror') || host.querySelector('.tp-value'))) || barEl;
            triggerBurst(anchor);
        }

        state.jobStateMap.set(barEl, nextState);
        return nextState;
    }

    function findActiveSegmentedItem(groupEl) {
        if (!groupEl || groupEl.nodeType !== 1) {
            return null;
        }
        const items = groupEl.querySelectorAll('.btn, [role="tab"], button, a');
        if (items.length < 2) {
            return null;
        }
        for (let i = 0; i < items.length; i++) {
            const item = items[i];
            if (
                item.classList.contains('active')
                || item.matches('[aria-pressed="true"], [aria-selected="true"], [aria-current="true"]')
            ) {
                return item;
            }
        }
        return null;
    }

    function syncSegmented(groupEl) {
        if (!groupEl || groupEl.nodeType !== 1) {
            return false;
        }
        const items = groupEl.querySelectorAll('.btn, [role="tab"], button, a');
        if (items.length < 2) {
            return false;
        }
        const active = findActiveSegmentedItem(groupEl);
        state.segActiveMap.set(groupEl, active);
        let thumb = null;
        for (let i = 0; i < groupEl.children.length; i++) {
            if (groupEl.children[i].classList && groupEl.children[i].classList.contains('axSegThumb')) {
                thumb = groupEl.children[i];
                break;
            }
        }
        if (!active && !thumb) {
            return false;
        }
        addClass(groupEl, 'axSegHost');
        if (!thumb) {
            thumb = document.createElement('span');
            thumb.className = 'axSegThumb';
            thumb.setAttribute('aria-hidden', 'true');
            groupEl.insertBefore(thumb, groupEl.firstChild);
        }
        if (!active) {
            removeClass(thumb, 'axSegReady');
            return false;
        }
        const gRect = groupEl.getBoundingClientRect();
        const aRect = active.getBoundingClientRect();
        if (aRect.width <= 0 || aRect.height <= 0) {
            removeClass(thumb, 'axSegReady');
            return false;
        }
        const x = Math.max(0, aRect.left - gRect.left).toFixed(1) + 'px';
        const y = Math.max(0, aRect.top - gRect.top).toFixed(1) + 'px';
        const w = aRect.width.toFixed(1) + 'px';
        const h = aRect.height.toFixed(1) + 'px';
        if (thumb.dataset.axSegGeom !== x + '|' + y + '|' + w + '|' + h) {
            thumb.dataset.axSegGeom = x + '|' + y + '|' + w + '|' + h;
            thumb.style.setProperty('--axsegx', x);
            thumb.style.setProperty('--axsegy', y);
            thumb.style.setProperty('--axsegw', w);
            thumb.style.setProperty('--axsegh', h);
        }
        if (!thumb.classList.contains('axSegReady')) {
            thumb.classList.add('axSegReady');
        }
        return true;
    }

    function confirmAction(btnEl, kind) {
        if (!btnEl || btnEl.nodeType !== 1) {
            return false;
        }
        const mode = (kind === 'copy' || kind === 'download') ? kind : 'save';
        btnEl.classList.add('axMorphHost');
        const prev = state.confirmTimerMap.get(btnEl);
        if (prev) {
            clearTimeout(prev.t1);
            clearTimeout(prev.t2);
        }
        const reduced = isReducedMotion();
        btnEl.classList.remove('axMorphBusy', 'axMorphDone', 'axMorphAck', 'axDlDrop');
        btnEl.dataset.axState = mode === 'copy' ? 'done' : 'busy';

        if (mode === 'copy') {
            btnEl.classList.add('axMorphDone');
            const t2 = setTimeout(() => {
                btnEl.classList.remove('axMorphDone');
                btnEl.dataset.axState = 'idle';
                state.confirmTimerMap.delete(btnEl);
            }, 1500);
            state.confirmTimerMap.set(btnEl, { t1: 0, t2 });
            return true;
        }

        if (mode === 'download') {
            btnEl.classList.add('axDlDrop');
        } else {
            btnEl.classList.add('axMorphBusy');
        }

        const busyMs = reduced ? 20 : 380;
        const t1 = setTimeout(() => {
            btnEl.classList.remove('axMorphBusy', 'axDlDrop');
            btnEl.classList.add('axMorphDone');
            btnEl.dataset.axState = 'done';
            const t2 = setTimeout(() => {
                btnEl.classList.remove('axMorphDone');
                btnEl.dataset.axState = 'idle';
                state.confirmTimerMap.delete(btnEl);
            }, 1500);
            state.confirmTimerMap.set(btnEl, { t1: 0, t2 });
        }, busyMs);
        state.confirmTimerMap.set(btnEl, { t1, t2: 0 });
        return true;
    }

    function acknowledgeAction(btnEl, kind) {
        if (!btnEl || btnEl.nodeType !== 1) {
            return false;
        }
        const mode = (kind === 'copy' || kind === 'download') ? kind : 'save';
        btnEl.classList.add('axMorphHost');
        const prev = state.confirmTimerMap.get(btnEl);
        if (prev) {
            clearTimeout(prev.t1);
            clearTimeout(prev.t2);
        }
        btnEl.classList.remove('axMorphBusy', 'axMorphDone', 'axMorphAck', 'axDlDrop');
        const reduced = isReducedMotion();

        if (mode === 'copy') {
            btnEl.classList.add('axMorphAck');
            btnEl.dataset.axState = 'ack';
            const t2 = setTimeout(() => {
                btnEl.classList.remove('axMorphAck');
                btnEl.dataset.axState = 'idle';
                state.confirmTimerMap.delete(btnEl);
            }, reduced ? 20 : 420);
            state.confirmTimerMap.set(btnEl, { t1: 0, t2 });
            return true;
        }

        const cls = mode === 'download' ? 'axDlDrop' : 'axMorphBusy';
        btnEl.classList.add(cls);
        btnEl.dataset.axState = 'busy';
        const durMs = reduced ? 20 : (mode === 'download' ? 360 : 420);
        const t2 = setTimeout(() => {
            btnEl.classList.remove(cls);
            btnEl.dataset.axState = 'idle';
            state.confirmTimerMap.delete(btnEl);
        }, durMs);
        state.confirmTimerMap.set(btnEl, { t1: 0, t2 });
        return true;
    }

    function triggerStamp(btnEl) {
        if (!btnEl || btnEl.nodeType !== 1) {
            return false;
        }
        restartAnimClass(btnEl, 'axStamping', 300);
        return true;
    }

    function triggerLatch(btnEl) {
        if (!btnEl || btnEl.nodeType !== 1) {
            return false;
        }
        restartAnimClass(btnEl, 'axLatching', 300);
        return true;
    }

    function triggerSpin(btnEl) {
        if (!btnEl || btnEl.nodeType !== 1) {
            return false;
        }
        restartAnimClass(btnEl, 'axSpinning', 460);
        return true;
    }

    function shakeInvalid(inputEl) {
        if (!inputEl || inputEl.nodeType !== 1) {
            return false;
        }
        restartAnimClass(inputEl, 'axShaking', 320);
        return true;
    }

    function triggerThemeMorph() {
        const icon = document.querySelector('#theme-icon');
        if (icon) {
            restartAnimClass(icon, 'axThemeMorph', 340);
        }
    }

    function bindDropZones(root) {
        const scope = root || document;
        const inputs = scope.querySelectorAll(DROP_INPUT_SELECTOR);
        for (let i = 0; i < inputs.length; i++) {
            const inp = inputs[i];
            const zone = (inp.closest && inp.closest('[data-ax-dropzone]')) || inp.parentElement;
            if (!zone || zone.dataset.axDropBound === '1') {
                continue;
            }
            zone.classList.add('axDropZone');
            zone.dataset.axDropBound = '1';
        }
    }

    function scheduleSync() {
        if (state.paused || isPageHidden() || state.rafSync) {
            return;
        }
        const schedule = typeof window.requestAnimationFrame === 'function'
            ? window.requestAnimationFrame
            : (fn) => setTimeout(fn, 16);
        state.rafSync = schedule(() => {
            state.rafSync = 0;
            refresh();
        });
    }

    function isInternalMicroNode(el) {
        if (!el || !el.closest) {
            return false;
        }
        return Boolean(el.closest('.axOdoMirror, .axScrubberWrap, .axSparkLayer, .axLoaderStage, .axSegThumb'));
    }

    function refresh(root) {
        const scope = root || document;

        const audios = scope.querySelectorAll(SCRUBBER_AUDIO_SELECTOR);
        for (let i = 0; i < audios.length; i++) {
            upgradeAudio(audios[i]);
        }

        const bars = scope.querySelectorAll(PROGRESS_BAR_SELECTOR);
        for (let i = 0; i < bars.length; i++) {
            syncJobState(bars[i]);
        }

        const counters = scope.querySelectorAll(COUNTER_SELECTOR);
        for (let i = 0; i < counters.length; i++) {
            syncCounterMirror(counters[i]);
        }

        const groups = scope.querySelectorAll(SEGMENTED_SELECTOR);
        for (let i = 0; i < groups.length; i++) {
            syncSegmented(groups[i]);
        }

        bindDropZones(scope);
        hydrateDeclarativeLoaders(scope);

        if (state.mainObserver && typeof state.mainObserver.takeRecords === 'function') {
            state.mainObserver.takeRecords();
        }
    }

    function handleDelegatedClick(event) {
        const target = event.target && event.target.closest ? event.target.closest('[role="tab"], button, a') : null;
        if (!target || target.disabled) {
            return;
        }

        if (target.matches('.casting-mark, .voice-review-button, [data-ax-stamp]')) {
            triggerStamp(target);
        }

        if (target.matches('[data-ax-lock]') || target.querySelector('.fa-lock, .fa-unlock, .fa-lock-open')) {
            triggerLatch(target);
        }

        if (target.querySelector('.fa-sync, .fa-sync-alt, .fa-rotate, .fa-rotate-right, .fa-arrows-rotate')) {
            triggerSpin(target);
        }

        if (target.matches('#casting-play-all, #casting-review-play, #btn-play-seq, #editor-line-play') || target.querySelector('.fa-play, .fa-pause')) {
            if (!target.classList.contains('axScrubberBtn')) {
                restartAnimClass(target, 'axPlayFlip', 260);
            }
        }

        if (target.matches('[data-ax-confirm="copy"]')) {
            confirmAction(target, 'copy');
        } else if (target.matches('[data-ax-confirm="download"]')) {
            confirmAction(target, 'download');
        } else if (target.matches('[data-ax-confirm="save"]')) {
            confirmAction(target, 'save');
        } else if (target.querySelector('.fa-copy')) {
            acknowledgeAction(target, 'copy');
        } else if (target.querySelector('.fa-download')) {
            acknowledgeAction(target, 'download');
        } else if (
            target.matches('[data-config-save-action], #btn-design-save, #dsb-btn-save, #manual-llm-submit')
            || target.querySelector('.fa-save, .fa-paper-plane, .fa-file-export')
        ) {
            acknowledgeAction(target, 'save');
        }

        const segGroup = target.closest(SEGMENTED_SELECTOR);
        if (segGroup) {
            setTimeout(() => {
                syncSegmented(segGroup);
            }, 0);
        }
    }

    function handleDelegatedChange(event) {
        const target = event.target;
        if (!target || target.nodeType !== 1) {
            return;
        }
        if (target.matches('[type="number"]')) {
            const prev = state.numberValMap.get(target);
            const cur = Number(target.value);
            if (Number.isFinite(prev) && Number.isFinite(cur) && cur !== prev) {
                restartAnimClass(target, cur > prev ? 'axNudgeUp' : 'axNudgeDn', 260);
            }
            if (Number.isFinite(cur)) {
                state.numberValMap.set(target, cur);
            }
        }
        if (target.matches('[type="checkbox"]') && event.type === 'change') {
            const isSwitch = target.matches('[role="switch"]') || Boolean(target.closest && target.closest('.form-switch'));
            if (target.checked && !isSwitch) {
                restartAnimClass(target, 'axCheckPop', 280);
            }
        }
        if (target.matches('[type="file"]')) {
            const zone = target.closest('.axDropZone');
            if (zone && target.files && target.files.length > 0) {
                zone.classList.remove('axDragOver');
                zone.classList.add('axDropped');
            }
        }
    }

    function handleDelegatedInvalid(event) {
        if (event.target && event.target.nodeType === 1) {
            shakeInvalid(event.target);
        }
    }

    function handleDragEnter(event) {
        const zone = event.target && event.target.closest ? event.target.closest('.axDropZone') : null;
        if (!zone) {
            return;
        }
        const depth = (state.dragDepthMap.get(zone) || 0) + 1;
        state.dragDepthMap.set(zone, depth);
        zone.classList.add('axDragOver');
    }

    function handleDragOver(event) {
        const zone = event.target && event.target.closest ? event.target.closest('.axDropZone') : null;
        if (!zone) {
            return;
        }
        zone.classList.add('axDragOver');
    }

    function handleDragLeave(event) {
        const zone = event.target && event.target.closest ? event.target.closest('.axDropZone') : null;
        if (!zone) {
            return;
        }
        const depth = Math.max(0, (state.dragDepthMap.get(zone) || 1) - 1);
        state.dragDepthMap.set(zone, depth);
        if (depth === 0) {
            zone.classList.remove('axDragOver');
        }
    }

    function handleDrop(event) {
        const zone = event.target && event.target.closest ? event.target.closest('.axDropZone') : null;
        if (!zone) {
            return;
        }
        state.dragDepthMap.set(zone, 0);
        zone.classList.remove('axDragOver');
        zone.classList.add('axDropped');
    }

    function startObservers() {
        if (typeof MutationObserver !== 'function') {
            return;
        }
        const root = document.documentElement;
        if (root && !state.rootObserver) {
            state.rootObserver = new MutationObserver(() => {
                const nowHidden = isPageHidden();
                if (nowHidden && !state.paused) {
                    pause();
                    return;
                }
                if (!nowHidden && state.paused) {
                    resume();
                }
                const nextTheme = getThemeKey();
                if (nextTheme !== state.lastTheme) {
                    state.lastTheme = nextTheme;
                    triggerThemeMorph();
                    scheduleSync();
                }
            });
            state.rootObserver.observe(root, {
                attributes: true,
                attributeFilter: ['class', 'data-theme'],
            });
        }

        if (state.paused || isPageHidden()) {
            return;
        }

        const main = document.querySelector('#app-main') || document.body;
        if (main && !state.mainObserver) {
            state.mainObserver = new MutationObserver((records) => {
                let needsSync = false;
                for (let i = 0; i < records.length; i++) {
                    const rec = records[i];
                    const node = rec.target;
                    if (!node) {
                        continue;
                    }
                    const el = node.nodeType === 1 ? node : node.parentElement;
                    if (!el) {
                        continue;
                    }
                    if (el.closest && el.closest('#chunks-table-body')) {
                        continue;
                    }
                    if (isInternalMicroNode(el)) {
                        continue;
                    }
                    if (rec.type === 'childList') {
                        let onlyInternal = true;
                        const added = rec.addedNodes || [];
                        for (let j = 0; j < added.length; j++) {
                            const child = added[j];
                            if (child.nodeType !== 1 || !isInternalMicroNode(child)) {
                                onlyInternal = false;
                                break;
                            }
                        }
                        const removed = rec.removedNodes || [];
                        if (onlyInternal && added.length > 0 && removed.length === 0) {
                            continue;
                        }
                    }
                    if (rec.type === 'attributes') {
                        if (el.matches && el.matches('[aria-invalid="true"]')) {
                            shakeInvalid(el);
                        }
                        if (el.matches && el.matches(PROGRESS_BAR_SELECTOR)) {
                            syncJobState(el);
                        } else if (String(el.tagName || '').toLowerCase() === 'audio' && state.scrubberMap.has(el)) {
                            state.scrubberMap.get(el).syncVisibility();
                        } else if (el.matches && el.matches('.tp-wrap')) {
                            const bar = el.querySelector(PROGRESS_BAR_SELECTOR);
                            if (bar) {
                                syncJobState(bar);
                            }
                        } else if (el.matches && el.matches('.tp-fill')) {
                            const bar = el.closest(PROGRESS_BAR_SELECTOR);
                            if (bar) {
                                syncJobState(bar);
                            }
                        } else if (el.matches && el.matches(COUNTER_SELECTOR)) {
                            syncCounterMirror(el);
                        } else if (el.closest && el.closest(SEGMENTED_SELECTOR)) {
                            const seg = el.closest(SEGMENTED_SELECTOR);
                            if (
                                rec.attributeName === 'hidden'
                                || rec.attributeName === 'style'
                                || findActiveSegmentedItem(seg) !== state.segActiveMap.get(seg)
                            ) {
                                syncSegmented(seg);
                            }
                        }
                        continue;
                    }
                    if (el.matches && el.matches(COUNTER_SELECTOR)) {
                        syncCounterMirror(el);
                        continue;
                    }
                    needsSync = true;
                }
                if (state.mainObserver && typeof state.mainObserver.takeRecords === 'function') {
                    state.mainObserver.takeRecords();
                }
                if (needsSync) {
                    scheduleSync();
                }
            });
            state.mainObserver.observe(main, {
                childList: true,
                subtree: true,
                characterData: true,
                attributes: true,
                attributeFilter: ['class', 'style', 'hidden', 'aria-valuenow', 'aria-pressed', 'aria-selected', 'aria-current', 'aria-invalid', 'data-tp-state'],
            });
        }
    }

    function pause() {
        state.paused = true;
        if (state.mainObserver) {
            state.mainObserver.disconnect();
            state.mainObserver = null;
        }
        if (state.rafSync) {
            if (typeof window.cancelAnimationFrame === 'function') {
                window.cancelAnimationFrame(state.rafSync);
            } else {
                clearTimeout(state.rafSync);
            }
            state.rafSync = 0;
        }
    }

    function resume() {
        if (!state.paused && state.mainObserver) {
            return;
        }
        state.paused = false;
        if (!isPageHidden()) {
            startObservers();
            refresh();
        }
    }

    function init() {
        if (state.initialized) {
            refresh();
            return;
        }
        state.initialized = true;
        state.lastTheme = getThemeKey();

        document.addEventListener('click', handleDelegatedClick, false);
        document.addEventListener('change', handleDelegatedChange, false);
        document.addEventListener('input', handleDelegatedChange, false);
        document.addEventListener('invalid', handleDelegatedInvalid, true);
        document.addEventListener('dragenter', handleDragEnter, false);
        document.addEventListener('dragover', handleDragOver, false);
        document.addEventListener('dragleave', handleDragLeave, false);
        document.addEventListener('drop', handleDrop, false);

        document.addEventListener('visibilitychange', () => {
            if (isPageHidden()) {
                pause();
            } else {
                resume();
            }
        }, false);

        window.addEventListener('resize', () => {
            if (!state.paused && !isPageHidden()) {
                const groups = document.querySelectorAll(SEGMENTED_SELECTOR);
                for (let i = 0; i < groups.length; i++) {
                    syncSegmented(groups[i]);
                }
            }
        }, false);

        if (isPageHidden()) {
            state.paused = true;
            startObservers();
        } else {
            refresh();
            startObservers();
        }
    }

    window.AlexandriaMicro = {
        THEMES,
        init,
        refresh,
        pause,
        resume,
        isPaused() {
            return Boolean(state.paused);
        },
        upgradeAudio,
        renderOdometer,
        syncCounterMirror,
        triggerBurst,
        confirmAction,
        acknowledgeAction,
        shakeInvalid,
        triggerStamp,
        triggerLatch,
        triggerSpin,
        triggerThemeMorph,
        createLoader,
        syncSegmented,
        syncJobState,
        buildSpeechEnvelope,
        buildWaveformPathStrings,
        formatTimecode,
    };

    if (document.readyState === 'loading') {
        document.addEventListener('DOMContentLoaded', init, { once: true });
    } else {
        init();
    }
})();
