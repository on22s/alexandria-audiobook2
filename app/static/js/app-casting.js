// Casting library (#1532): browse, review and cast designed voices across books.
// Every value from the catalogue (LLM-written descriptions included) renders as text, never HTML.
(() => {
    'use strict';
    const el = id => document.getElementById('casting-' + id);
    const PAGE = 48, TOP_TONES = 24, TOP_TEXTURES = 16;
    const STATUSES = ['unreviewed', 'shortlist', 'callback', 'reject'];
    const PRIORITIES = ['none', 'low', 'medium', 'high'];
    const FIELDS = ['book', 'gender', 'age', 'tone', 'texture', 'status', 'priority', 'tag', 'source', 'name',
                    'collection', 'stars', 'circles'];
    const DEFAULTS = {status: 'unreviewed', priority: 'none', notes: '', tags: [], tag_colors: {}, stars: [],
                      circles: [], collections: []};
    function statusLabel(value, live = false) {
        const message = {unreviewed: uiMessage('casting.status.unreviewed', 'Unreviewed'), shortlist: uiMessage('casting.status.shortlist', 'Shortlist'), callback: uiMessage('casting.status.callback', 'Callback'), reject: uiMessage('casting.status.reject', 'Reject')}[value];
        return live || message === undefined ? message : String(message);
    }
    const STATUS_CLASS = {unreviewed: 'bg-secondary', shortlist: 'bg-success', callback: 'bg-warning text-dark', reject: 'bg-danger'};
    function priorityLabel(value, live = false) {
        const message = {none: uiMessage('casting.priority.none', 'No priority'), low: uiMessage('casting.priority.low', 'Low priority'), medium: uiMessage('casting.priority.medium', 'Medium priority'), high: uiMessage('casting.priority.high', 'High priority')}[value];
        return live || message === undefined ? message : String(message);
    }
    const PRIORITY_CLASS = {none: 'bg-secondary', low: 'bg-info text-dark', medium: 'bg-warning text-dark', high: 'bg-danger'};
    const NEUTRAL_TAG_CLASS = 'casting-tag-neutral';
    const HEALTH = {missing_audio: 'Missing audio', no_description: 'No description', duplicate_names: 'Duplicate names', no_sample: 'No sample line', skipped: 'Skipped folders'};
    function healthLabel(key) { return {missing_audio: t('casting.health.missing-audio', 'Missing audio'), no_description: t('casting.health.no-description', 'No description'), duplicate_names: t('casting.health.duplicate-names', 'Duplicate names'), no_sample: t('casting.health.no-sample', 'No sample line'), skipped: t('casting.health.skipped', 'Skipped folders')}[key]; }
    const GENDERS = ['Male', 'Female', 'Ambiguous / mixed', 'Not specified'];
    const AGES = ['Child', 'Teen', 'Young Adult', 'Adult', 'Older / Elderly', 'Ancient / Ageless', 'Not specified'];
    const panelStates = new Map();
    let s = {voices: [], marks: {}, skipped: [], view: 'cards', shown: PAGE, chips: new Set(), epoch: 0, bound: false, mode: 'active',
             speakers: [], speakerRequest: 0, review: null, playing: null, queue: null, variant: '', collections: [], shared: [],
             collectionEpoch: 0, collectionRequest: 0, research: null, playSeconds: 8, playFull: false, playToken: 0, timer: null,
             markSeq: new Map()};

    // ---- pure helpers (also used by the tests) ----
    function parseQuery(text) {
        const terms = [], words = [], unknown = [];
        for (const raw of String(text || '').match(/-?"[^"]*"|\S+/g) || []) {
            const negate = raw.startsWith('-') && raw.length > 1;
            const token = (negate ? raw.slice(1) : raw).replace(/"/g, '').trim().toLowerCase();
            if (!token) { continue; }
            const at = token.indexOf(':');
            if (at > 0) {
                const field = token.slice(0, at), value = token.slice(at + 1);
                if (FIELDS.includes(field) && value) { terms.push({field, value, negate}); continue; }
                unknown.push(field);
            }
            words.push({value: token, negate});
        }
        return {terms, words, unknown};
    }
    function markOf(marks, id) {
        const stored = marks[id] || {};
        return {...DEFAULTS, ...stored, tags: [...(stored.tags || [])], tag_colors: copyTagColors(stored.tag_colors),
                stars: [...(stored.stars || [])], circles: [...(stored.circles || [])],
                collections: [...(stored.collections || [])]};
    }
    function lifecycleOf(id) {
        const lifecycle = (s.marks[id] || {}).lifecycle;
        return lifecycle === 'trashed' || lifecycle === 'deleted' ? lifecycle : 'active';
    }
    function getModeVoices() {
        return s.voices.filter(voice => lifecycleOf(voice.id) === s.mode);
    }
    function copyTagColors(value) {
        const colors = {};
        if (!value || typeof value !== 'object' || Array.isArray(value)) { return colors; }
        for (const [tag, color] of Object.entries(value)) {
            if (typeof tag === 'string' && tag && typeof color === 'string') {
                Object.defineProperty(colors, tag, {value: color, enumerable: true, writable: true, configurable: true});
            }
        }
        return colors;
    }
    function tagColorOf(mark, tag) {
        const research = window.CastingResearch;
        return research && typeof research.tagColorOf === 'function' ? research.tagColorOf(mark, tag) : '';
    }
    function tagColorClass(color) {
        const research = window.CastingResearch;
        return research && typeof research.tagColorClass === 'function' ? research.tagColorClass(color) : '';
    }
    function fieldValues(voice, mark, field) {
        const t = voice.tags || {};
        const values = {book: [voice.book_id], gender: [t.gender], age: t.ages, tone: t.tones, texture: t.textures,
            status: [mark.status], priority: [mark.priority], tag: mark.tags, source: [voice.source], name: [voice.name],
            collection: mark.collections, stars: mark.stars, circles: mark.circles}[field];
        return (values || []).filter(v => typeof v === 'string').map(v => v.toLowerCase());
    }
    const chipKey = (field, value) => JSON.stringify([String(field), String(value)]);
    function chipPair(key) {
        try {
            const pair = JSON.parse(key);
            return Array.isArray(pair) && pair.length === 2 ? {field: String(pair[0]), value: String(pair[1])} : null;
        } catch (error) {
            return null;
        }
    }
    // "male" must not match "female", but "young" may match "young adult".
    const matchesValue = (values, value) => values.some(v => v.startsWith(value));
    function voiceMatches(voice, mark, query, picks) {
        for (const {field, value, negate} of query.terms) {
            if (matchesValue(fieldValues(voice, mark, field), value) === negate) { return false; }
        }
        const haystack = [voice.name, voice.description, voice.ref_text].join(' ').toLowerCase();
        for (const {value, negate} of query.words) {
            if (haystack.includes(value) === negate) { return false; }
        }
        for (const [field, value] of Object.entries(picks.selects || {})) {
            if (value && !fieldValues(voice, mark, field).includes(value.toLowerCase())) { return false; }
        }
        for (const chip of picks.chips || []) {
            const pair = chipPair(chip);
            if (!pair) { continue; }
            if (!fieldValues(voice, mark, pair.field).includes(pair.value.toLowerCase())) { return false; }
        }
        if (s.research && !s.research.matches(voice, mark)) { return false; }
        return true;
    }
    function filterVoices(voices, marks, text, picks = {}) {
        const query = parseQuery(text);
        const groups = getNameGroups(voices);
        return voices.filter(v => voiceMatches(v, markOf(marks, v.id), query, picks)
            && (!picks.variant || getNameKey(v.name) === picks.variant)
            && (!picks.health || getHealthFlags(v, groups).includes(picks.health)));
    }
    const getNameKey = name => String(name || '').trim().toLowerCase().replace(/\s+/g, ' ');
    function getNameGroups(voices) {
        const groups = new Map();
        for (const voice of voices) {
            const key = getNameKey(voice.name);
            if (!groups.has(key)) { groups.set(key, []); }
            groups.get(key).push(voice);
        }
        return groups;
    }
    function getHealthFlags(voice, groups) {
        return [!voice.audio_present && 'missing_audio', !String(voice.description || '').trim() && 'no_description',
            (groups.get(getNameKey(voice.name)) || []).length > 1 && 'duplicate_names',
            !String(voice.ref_text || '').trim() && 'no_sample'].filter(Boolean);
    }
    function getHealthCounts(voices, skipped) {
        const counts = Object.fromEntries(Object.keys(HEALTH).map(key => [key, 0])), groups = getNameGroups(voices);
        for (const voice of voices) {
            for (const flag of getHealthFlags(voice, groups)) { counts[flag]++; }
        }
        counts.skipped = skipped.length;
        return counts;
    }
    function getCoverage(voices, field) {
        const columns = field === 'gender' ? GENDERS : AGES;
        const totals = new Map(), indices = new Map(columns.map((value, index) => [value.toLowerCase(), index]));
        for (const voice of voices) {
            if (!totals.has(voice.book_id)) { totals.set(voice.book_id, columns.map(() => 0)); }
            for (const value of new Set(fieldValues(voice, {}, field))) {
                if (indices.has(value)) { totals.get(voice.book_id)[indices.get(value)]++; }
            }
        }
        return {columns, rows: [...totals.keys()].sort().map(book => ({book, counts: totals.get(book)}))};
    }
    function countValues(voices, marks, field) {
        const counts = new Map();
        for (const v of voices) {
            for (const value of new Set(fieldValues(v, markOf(marks, v.id), field))) { counts.set(value, (counts.get(value) || 0) + 1); }
        }
        return [...counts.entries()].sort((a, b) => b[1] - a[1] || a[0].localeCompare(b[0]));
    }
    function sortVoices(voices, marks, mode) {
        const rank = {status: v => STATUSES.indexOf(markOf(marks, v.id).status),
                      priority: v => -PRIORITIES.indexOf(markOf(marks, v.id).priority),
                      book: v => (v.book_id || '').toLowerCase()}[mode];
        return [...voices].sort((a, b) => {
            const ra = rank ? rank(a) : 0, rb = rank ? rank(b) : 0;
            return (ra < rb ? -1 : ra > rb ? 1 : 0) || a.name.localeCompare(b.name) || a.id.localeCompare(b.id);
        });
    }
    const previewUrl = url => url ? url.split('/').map(encodeURIComponent).join('/') : '';

    // ---- DOM ----
    function node(tag, text, cls) {
        const n = document.createElement(tag);
        if (text !== undefined && text !== null) { renderUiMessage(n, text); }
        if (cls) { n.className = cls; }
        return n;
    }
    function button(text, cls, action, label) {
        const b = node('button', text, cls);
        b.type = 'button';
        if (label) { b.setAttribute('aria-label', label); }
        b.addEventListener('click', action);
        return b;
    }
    function select(options, value, label, onChange) {
        const sel = node('select', undefined, 'form-select form-select-sm w-auto');
        sel.setAttribute('aria-label', label);
        for (const [val, text] of options) { const o = node('option', text); o.value = val; sel.append(o); }
        sel.value = value;
        sel.addEventListener('change', () => onChange(sel.value));
        return sel;
    }
    const status = text => { el('summary').textContent = text; };
    const playbackStatus = text => { const control = el('playback-status'); if (control) { control.textContent = text; } };
    const loadStatus = text => { el('load-status').textContent = text; };
    function picks() {
        return {selects: {book: el('book').value, gender: el('gender').value, age: el('age').value, status: el('status').value},
                chips: [...s.chips], health: el('health').value, variant: s.variant};
    }
    function visible() {
        return sortVoices(filterVoices(getModeVoices(), s.marks, el('search').value, picks()), s.marks, el('sort').value);
    }
    function fillSelect(id, values, anyLabel, labelOf = value => value) {
        const sel = el(id), current = sel.value;
        const first = node('option', anyLabel); first.value = '';
        sel.replaceChildren(first);
        for (const value of values) { const o = node('option', labelOf(value)); o.value = value; sel.append(o); }
        sel.value = values.includes(current) ? current : '';
    }
    function renderFilters() {
        const modeList = getModeVoices();
        fillSelect('book', [...new Set(modeList.map(v => v.book_id))].sort(), t('casting.filter.all-books', 'All books'));
        fillSelect('gender', [...new Set(modeList.map(v => v.tags.gender))], t('casting.filter.any', 'Any'), value => getCastingTaxonomyLabel(value, true));
        fillSelect('age', [...new Set(modeList.flatMap(v => v.tags.ages))], t('casting.filter.any', 'Any'), value => getCastingTaxonomyLabel(value, true));
        fillSelect('status', STATUSES, uiMessage('casting.filter.any', 'Any'), value => statusLabel(value, true));
        const selected = el('health').value;
        const counts = getHealthCounts(modeList, s.skipped);
        el('health').replaceChildren(...[['', t('casting.health.all', 'All data health')], ...Object.keys(HEALTH).map(key =>
            [key, healthLabel(key) + ' (' + counts[key] + ')'])].map(([value, text]) => {
            const option = node('option', text); option.value = value; return option;
        }));
        el('health').value = selected;
        el('health-counts').replaceChildren(node('span', s.mode === 'trashed' ? t('casting.health.trash', 'Trash:') + ' ' : t('casting.health.active-library', 'Active library:') + ' ', 'text-muted'),
            ...Object.keys(HEALTH).map(key => node('span', healthLabel(key) + ': ' + counts[key], 'badge bg-secondary me-1')));
    }
    function renderCoverage(list) {
        const wrap = el('coverage'); wrap.replaceChildren();
        for (const field of ['gender', 'age']) {
            const {columns, rows} = getCoverage(list, field), table = node('table', undefined, 'table table-sm table-bordered');
            const header = node('tr');
            for (const label of [field === 'gender' ? t('casting.coverage.book-gender', 'Book / gender') : t('casting.coverage.book-age', 'Book / age'), ...columns.map(value => getCastingTaxonomyLabel(value, true))]) { header.append(node('th', label)); }
            const head = node('thead'); head.append(header); table.append(head);
            const body = node('tbody'), combinations = [];
            for (const row of rows) {
                const tr = node('tr'); tr.append(node('th', row.book));
                row.counts.forEach((count, index) => {
                    tr.append(node('td', count)); combinations.push({book: row.book, value: columns[index], count});
                });
                body.append(tr);
            }
            table.append(body); wrap.append(table);
            combinations.sort((left, right) => left.count - right.count || left.book.localeCompare(right.book) || left.value.localeCompare(right.value));
            wrap.append(node('p', combinations.length ? t('casting.coverage.thinnest', 'Thinnest combinations (up to 12):') : t('casting.coverage.none', 'No matching voices.'), 'small text-muted'));
            for (const combo of combinations.slice(0, 12)) {
                const badge = node('span', undefined, 'badge bg-light text-dark border me-1 mb-2');
                setUiMessage(badge, 'casting.coverage.combination', '{book} / {value}: {count}', () => ({
                    book: combo.book, value: getCastingTaxonomyLabel(combo.value), count: combo.count
                }));
                wrap.append(badge);
            }
        }
        wrap.append(node('p', formatUiSafetyText('safety.casting.coverage_note', 'Keyword tags, not audio measurements. Ages can overlap; missing combinations count as zero within books in this view.'), 'small text-muted'));
    }
    function renderChips(list) {
        if (s.research) { s.research.renderFilters(list); return; }
        for (const [field, id, top] of [['tone', 'tones', TOP_TONES], ['texture', 'textures', TOP_TEXTURES]]) {
            const counts = countValues(list, s.marks, field);
            const shown = counts.slice(0, top).map(([v]) => v);
            for (const chip of s.chips) {
                const pair = chipPair(chip);
                if (pair && pair.field === field && !shown.includes(pair.value)) { shown.push(pair.value); }
            }
            el(id).replaceChildren(...shown.map(value => {
                const key = chipKey(field, value), on = s.chips.has(key);
                const count = (counts.find(([v]) => v === value) || [value, 0])[1];
                const chip = button(`${getCastingTaxonomyLabel(value)} ${count}`, 'btn btn-sm ' + (on ? 'btn-secondary' : 'btn-outline-secondary'),
                    () => { if (on) { s.chips.delete(key); } else { s.chips.add(key); } s.shown = PAGE; render(); });
                setUiMessage(chip, 'casting.taxonomy.count', '{label} {count}', () => ({label: getCastingTaxonomyLabel(value), count}));
                chip.setAttribute('aria-pressed', String(on));
                return chip;
            }));
        }
    }
    function tagBadges(voice, extra, mark) {
        const wrap = node('div', undefined, 'mb-2' + (extra ? ' ' + extra : ''));
        const t = voice.tags;
        for (const [text, cls] of [[t.gender, 'bg-info text-dark'], ...t.ages.map(a => [a, 'bg-light text-dark border']),
                                   ...t.tones.slice(0, 4).map(x => [x, 'bg-light text-dark border']),
                                   ...t.textures.slice(0, 2).map(x => [x, 'bg-light text-secondary border'])]) {
            if (text && text !== 'Not specified') { wrap.append(node('span', getCastingTaxonomyLabel(text, true), 'badge me-1 ' + cls)); }
        }
        for (const tag of (mark && mark.tags) || []) {
            if (typeof tag !== 'string' || !tag) { continue; }
            wrap.append(customTagBadge(mark, tag));
        }
        return wrap;
    }
    function customTagBadge(mark, tag) {
        const color = tagColorOf(mark, tag);
        const badge = node('span', tag, 'badge me-1 casting-custom-tag '
            + (color ? tagColorClass(color) : NEUTRAL_TAG_CLASS));
        badge.dataset.castingCustomTag = tag;
        badge.setAttribute('title', color ? t('casting.tag.custom-with-color', 'Custom tag · {color}', {color}) : t('casting.tag.custom', 'Custom tag'));
        return badge;
    }
    function statusBar(voice, mark) {
        const bar = node('div', undefined, 'd-flex gap-1 mb-2 casting-status-bar');
        bar.dataset.castingStatusBar = voice.id;
        const status = STATUSES.includes(mark.status) ? mark.status : null;
        const statusBadge = node('span', status ? statusLabel(status) : t('casting.status.unknown', 'Unknown status'),
            'badge text-center ' + (status ? STATUS_CLASS[status] : 'bg-secondary'));
        statusBadge.dataset.castingStatus = mark.status;
        const priority = PRIORITIES.includes(mark.priority) ? mark.priority : 'none';
        const priorityBadge = node('span', PRIORITIES.includes(mark.priority) ? priorityLabel(priority) : t('casting.priority.unknown', 'Unknown priority'), 'badge text-center ' + PRIORITY_CLASS[priority]);
        priorityBadge.dataset.castingPriority = priority;
        bar.append(statusBadge, priorityBadge);
        return bar;
    }
    function playButton(voice) {
        const b = button('', 'btn btn-sm btn-outline-primary', () => togglePlay(voice, b), t('casting.voice.play-aria', 'Play {name}', {name: voice.name}));
        b.append(node('i', undefined, 'fas fa-play'));
        b.dataset.castingPlay = voice.id;
        b.dataset.castingFocus = 'play:' + voice.id;
        if (!voice.audio_present) { b.disabled = true; b.setAttribute('title', t('casting.voice.no-preview', 'This voice has no preview audio')); }
        return b;
    }
    function markControls(voice) {
        const mark = markOf(s.marks, voice.id), box = node('div', undefined, 'd-flex flex-wrap gap-1 align-items-center');
        const statusSelect = select(STATUSES.map(v => [v, statusLabel(v)]), mark.status, t('casting.voice.status-aria', 'Review status for {name}', {name: voice.name}),
                          value => saveMark(voice, {status: value}));
        statusSelect.dataset.castingFocus = 'status:' + voice.id;
        box.append(statusSelect);
        const prioritySelect = select(PRIORITIES.map(v => [v, priorityLabel(v)]),
                          mark.priority, t('casting.voice.priority-aria', 'Priority for {name}', {name: voice.name}), value => saveMark(voice, {priority: value}));
        prioritySelect.dataset.castingFocus = 'priority:' + voice.id;
        box.append(prioritySelect);
        const notes = node('textarea', mark.notes, 'form-control form-control-sm mt-1');
        notes.setAttribute('rows', '2'); notes.setAttribute('maxlength', '2000');
        notes.setAttribute('aria-label', t('casting.voice.notes-aria', 'Notes for {name}', {name: voice.name})); notes.setAttribute('placeholder', t('casting.voice.notes-placeholder', 'Notes'));
        notes.value = mark.notes;
        notes.dataset.castingFocus = 'notes:' + voice.id;
        notes.addEventListener('change', () => saveMark(voice, {notes: notes.value}));
        return [box, notes];
    }
    function castControls(voice) {
        const box = node('div', undefined, 'input-group input-group-sm mt-2');
        const trashed = lifecycleOf(voice.id) === 'trashed';
        const sel = node('select', undefined, 'form-select');
        sel.setAttribute('aria-label', t('casting.voice.cast-aria', 'Character to use {name} for', {name: voice.name}));
        const first = node('option', s.speakers.length ? t('casting.voice.use-for', 'Use for character…') : t('casting.voice.no-characters', 'No characters in the active book'));
        first.value = ''; sel.append(first);
        for (const name of s.speakers) { const o = node('option', name); o.value = name; sel.append(o); }
        const use = button(t('casting.voice.use', 'Use'), 'btn btn-outline-success', () => castVoice(voice, sel.value, use), t('casting.voice.use-aria', 'Use {name} for the chosen character', {name: voice.name}));
        use.disabled = !voice.audio_present || !s.speakers.length || trashed;
        if (trashed) { use.setAttribute('title', t('casting.voice.restore-title', 'Restore this voice from Trash before using it')); }
        box.append(sel, use);
        return box;
    }
    function card(voice, groups) {
        const col = node('div', undefined, 'col-md-6 col-xl-4');
        const c = node('div', undefined, 'card h-100'), body = node('div', undefined, 'card-body d-flex flex-column');
        const head = node('div', undefined, 'd-flex justify-content-between align-items-start mb-1');
        const title = node('div');
        if (s.research) { head.append(s.research.selectionBox(voice)); }
        title.append(node('span', voice.book_id, 'badge bg-secondary me-2'), node('strong', voice.name));
        head.append(title, playButton(voice));
        const mark = markOf(s.marks, voice.id);
        const tagNode = tagBadges(voice, 'casting-tags', mark);
        tagNode.dataset.castingVisibility = 'tags';
        body.append(head, statusBar(voice, mark), tagNode);
        const descriptionNode = node('p', voice.description || t('casting.voice.no-description', 'No description.'), 'small mb-1 casting-clamp casting-description');
        descriptionNode.dataset.castingVisibility = 'description';
        body.append(descriptionNode);
        if (voice.ref_text) {
            const sampleNode = node('p', '“' + voice.ref_text + '”', 'small text-muted fst-italic mb-2 casting-sample');
            sampleNode.dataset.castingVisibility = 'sample';
            body.append(sampleNode);
        }
        if (mark.notes) {
            body.append(node('p', mark.notes, 'small mb-2 casting-note'));
        }
        const foot = node('div', undefined, 'mt-auto');
        const count = (groups.get(getNameKey(voice.name)) || []).length;
        foot.append(button(count === 1 ? t('casting.voice.variants.one', '{count} variant', {count}) : t('casting.voice.variants.many', '{count} variants', {count}), 'btn btn-sm btn-outline-secondary mb-2', () => {
            el('search').value = ''; s.chips.clear();
            for (const id of ['book', 'gender', 'age', 'status', 'health']) { el(id).value = ''; }
            if (s.research) { s.research.clearFilters(); }
            s.variant = getNameKey(voice.name); rerender();
        }));
        const [statusControls, notes] = markControls(voice);
        foot.append(statusControls);
        if (!s.research) { foot.append(notes); }
        const assignment = node('details', undefined, 'mt-2');
        assignment.dataset.castingPanel = JSON.stringify([voice.id, 'assignment']);
        assignment.append(node('summary', t('casting.voice.use-section', 'Use this voice'), 'small'), castControls(voice), collectionControls(voice));
        foot.append(assignment);
        if (s.research) { foot.append(s.research.cardMarkControls(voice, notes)); }
        body.append(foot);
        c.append(body); col.append(c);
        return col;
    }
    function renderTaxonomyText(values) {
        const span = node('span');
        values.forEach((value, index) => {
            if (index) { span.append(node('span', ', ')); }
            span.append(node('span', getCastingTaxonomyLabel(value, true)));
        });
        return span;
    }
    function table(list) {
        const wrap = node('div', undefined, 'table-responsive'), tableNode = node('table', undefined, 'table table-sm table-hover align-middle mb-0');
        const head = node('thead'), hr = node('tr');
        const headings = s.research ? ['', '', t('casting.table.name', 'Name'), t('casting.table.book', 'Book'), t('casting.table.gender', 'Gender'), t('casting.table.age', 'Age'), t('casting.table.tone', 'Tone'), t('casting.table.status-priority', 'Status & prio'), t('casting.table.use-for', 'Use for'), t('casting.table.marks', 'Marks')]
            : ['', t('casting.table.name', 'Name'), t('casting.table.book', 'Book'), t('casting.table.gender', 'Gender'), t('casting.table.age', 'Age'), t('casting.table.tone', 'Tone'), t('casting.table.status-priority', 'Status & prio'), t('casting.table.use-for', 'Use for')];
        for (const h of headings) { hr.append(node('th', h)); }
        head.append(hr);
        const tbody = node('tbody');
        for (const v of list) {
            const tr = node('tr'), mark = markOf(s.marks, v.id);
            if (s.research) { const pick = node('td'); pick.append(s.research.selectionBox(v)); tr.append(pick); }
            const cells = [playButton(v), node('strong', v.name), v.book_id, renderTaxonomyText([v.tags.gender]), renderTaxonomyText(v.tags.ages),
                           renderTaxonomyText(v.tags.tones.slice(0, 4))];
            for (const cell of cells) { const td = node('td'); if (typeof cell === 'string') { td.textContent = cell; } else { td.append(cell); } tr.append(td); }
            const st = node('td');
            st.dataset.castingStatusPrio = v.id;
            const controlStack = node('div', undefined, 'd-flex flex-column gap-1');
            const statusSelect = select(STATUSES.map(x => [x, statusLabel(x)]), mark.status, t('casting.voice.status-aria', 'Review status for {name}', {name: v.name}),
                                        value => saveMark(v, {status: value}));
            statusSelect.dataset.castingFocus = 'status:' + v.id;
            const prioritySelect = select(PRIORITIES.map(x => [x, priorityLabel(x)]), mark.priority,
                                          t('casting.voice.priority-aria', 'Priority for {name}', {name: v.name}), value => saveMark(v, {priority: value}));
            prioritySelect.dataset.castingFocus = 'priority:' + v.id;
            controlStack.append(statusSelect, prioritySelect);
            st.append(controlStack);
            const use = node('td'); use.append(castControls(v));
            tr.append(st, use);
            if (s.research) { const marks = node('td'); marks.append(s.research.tableMarkControls(v)); tr.append(marks); }
            tbody.append(tr);
        }
        tableNode.append(head, tbody); wrap.append(tableNode);
        return wrap;
    }
    function captureFocus() {
        const active = document.activeElement;
        return active && active.dataset ? String(active.dataset.castingFocus || '') : '';
    }
    function restoreFocus(key) {
        if (!key) { return; }
        for (const candidate of document.querySelectorAll('[data-casting-focus]')) {
            if (candidate && candidate.dataset && candidate.dataset.castingFocus === key
                && typeof candidate.focus === 'function') {
                for (let parent = candidate.parentElement; parent; parent = parent.parentElement) {
                    if (parent.dataset && parent.dataset.castingPanel && !parent.open) { return; }
                    if (String(parent.tagName).toUpperCase() === 'DETAILS') { parent.open = true; }
                }
                candidate.focus(); return;
            }
        }
    }
    function render() {
        const list = visible(), page = s.research ? s.research.pageSlice(list) : list.slice(0, s.shown);
        const focus = captureFocus();
        for (const panel of el('results').querySelectorAll('[data-casting-panel]')) {
            panelStates.set(panel.dataset.castingPanel, !!panel.open);
        }
        renderChips(list);
        renderCoverage(list);
        el('skipped').replaceChildren();
        if (el('health').value === 'skipped') {
            el('skipped').append(node('p', s.skipped.length === 1 ? t('casting.skipped.one', '{count} skipped folder (not searchable as a voice).', {count: s.skipped.length}) : t('casting.skipped.many', '{count} skipped folders (not searchable as voices).', {count: s.skipped.length}), 'text-warning'));
            for (const entry of s.skipped) { el('skipped').append(node('div', entry.id + ': ' + entry.reason)); }
        }
        const modeList = getModeVoices();
        const reviewed = modeList.filter(v => markOf(s.marks, v.id).status !== 'unreviewed').length;
        const unknown = parseQuery(el('search').value).unknown;
        status(joinUiSentences([(modeList.length === 1 ? t('casting.summary.showing.one', 'Showing {shown} of {total} ({voices} voice, {reviewed} reviewed)', {shown: page.length, total: list.length, voices: modeList.length, reviewed}) : t('casting.summary.showing.many', 'Showing {shown} of {total} ({voices} voices, {reviewed} reviewed)', {shown: page.length, total: list.length, voices: modeList.length, reviewed})),
               unknown.length ? t('casting.summary.unknown-field', 'Unknown field: {fields}', {fields: unknown.join(', ')}) : '']));
        if (!modeList.length) {
            el('results').replaceChildren(node('p', s.mode === 'trashed' ? t('casting.results.trash-empty', 'Trash is empty.')
                : t('casting.results.no-active', 'No active voices. Check Trash, generate personas in the Voices step, or save voices in the Designer.'), 'text-muted mb-0'));
        } else if (!list.length) {
            el('results').replaceChildren(node('p', t('casting.results.none', 'No voices match these filters.'), 'text-muted mb-0'));
        } else if (s.view === 'table') {
            el('results').replaceChildren(table(page));
        } else {
            const row = node('div', undefined, 'row g-3');
            const groups = getNameGroups(modeList);
            row.append(...page.map(voice => card(voice, groups)));
            el('results').replaceChildren(row);
        }
        const more = el('more');
        if (more && !s.research) { more.hidden = list.length <= s.shown; }
        if (s.variant) { el('summary').textContent += ' ' + t('casting.summary.name-group', '| Name group: {name}', {name: s.variant}); }
        for (const panel of el('results').querySelectorAll('[data-casting-panel]')) {
            panel.open = panelStates.get(panel.dataset.castingPanel) === true;
        }
        restoreFocus(focus);
        if (s.research) { s.research.afterRender(list, page); }
    }

    function collectionControls(voice) {
        const box = node('div', undefined, 'input-group input-group-sm mt-2');
        const trashed = lifecycleOf(voice.id) === 'trashed';
        const name = node('input', undefined, 'form-control');
        name.value = voice.name; name.setAttribute('maxlength', '200');
        name.setAttribute('aria-label', t('casting.saved.member-aria', 'Saved cast member name for {name}', {name: voice.name}));
        const add = button(t('casting.saved.add', 'Add to saved cast'), 'btn btn-outline-secondary', async () => {
            if (trashed) { showToast(t('safety.casting.restore_before_cast', 'Restore this voice from Trash before adding it to a saved cast.'), 'warning'); return; }
            const cast = el('collection').value, member = name.value.trim();
            if (!cast || !member) { showToast(t('casting.saved.choose-first', 'Choose a saved cast and member name first.'), 'info'); return; }
            add.disabled = true;
            try {
                await API.post('/api/voice_library/catalog_member', {cast, voice_id: voice.id, name: member});
                showToast(t('casting.saved.added', 'Added {member} to {cast}.', {member, cast}), 'success');
                s.collectionEpoch++; el('collection-review').replaceChildren();
            } catch (error) { showActionError(t('casting.action.add-to-cast', 'Add catalogue voice to saved cast'), error); }
            finally { add.disabled = !voice.audio_present || lifecycleOf(voice.id) !== 'active'; }
        });
        add.disabled = !voice.audio_present || trashed;
        if (trashed) { add.setAttribute('title', t('casting.saved.restore-title', 'Restore this voice from Trash before adding it to a saved cast')); }
        box.append(name, add); return box;
    }
    async function loadCollections() {
        const request = ++s.collectionRequest, epoch = s.epoch;
        const library = await API.get('/api/voice_library');
        if (request !== s.collectionRequest || epoch !== s.epoch) { return false; }
        s.collections = library.casts || []; s.shared = library.shared || [];
        fillSelect('collection', s.collections.map(cast => cast.name), t('casting.saved.empty', 'Choose a saved cast'));
        return true;
    }
    async function createCollection() {
        const name = el('collection-name').value.trim();
        if (!name) { showToast(t('casting.saved.enter-name', 'Enter a saved cast name.'), 'info'); return; }
        const epoch = s.epoch;
        el('create-collection').disabled = true;
        try {
            await API.post('/api/voice_library/casts', {name});
            if (epoch !== s.epoch) { return; }
            const applied = await loadCollections();
            if (!applied || epoch !== s.epoch) { return; }
            el('collection').value = name; el('collection-name').value = '';
            s.collectionEpoch++; el('collection-review').replaceChildren();
        } catch (error) {
            if (epoch !== s.epoch) { return; }
            showActionError(t('casting.saved.create', 'Create saved cast'), error);
        } finally { el('create-collection').disabled = false; }
    }
    // The server sends the value of an option of #narrator-strategy. Its label is in the language of the page.
    const getNarratorSelectionLabel = value => document.querySelector(`#narrator-strategy option[value="${value}"]`)?.textContent ?? value;
    // The sentences are the CAST_NOTES of voice_library.py. An unknown one stays in English (#3748).
    function formatCastNote(item) {
        const values = {...item.message_values};
        for (const field of ['shown', 'wanted', 'previous']) {
            if (Object.hasOwn(values, field)) { values[field] = getNarratorSelectionLabel(values[field]); }
        }
        if (values.reason) {
            values.reason = describeApiError({message: values.reason.detail, messageKey: values.reason.message_key, messageValues: values.reason.message_values});
        }
        const notes = {
            alias_ended: () => t('voice.cast.note.alias_ended', '"Alias of" is now None for {name} (it was {alias}), because this cast has a voice for {name}.', values),
            one_person: () => t('voice.cast.note.one_person', '{name} still speaks with the voice of {other}, because both names are one person.', values),
            one_person_choose: () => t('voice.cast.note.one_person_choose', '{name} still speaks with the voice of {other}, because both names are one person. Choose the same cast voice for {other} too.', values),
            selection_unused: () => t('voice.cast.note.selection_unused', 'The narrator selection of {name} is now "{shown}", because this cast selects by "{wanted}" but has no saved versions. The book keeps its own: {versions}. To let narration choose from them, set the narrator selection to "{wanted}".', values),
            selection_unused_states: () => t('voice.cast.note.selection_unused_states', 'The narrator selection of {name} is now "{shown}", because this cast selects by "{wanted}" but has no saved versions. The book keeps its own: the character states. To let narration choose from them, set the narrator selection to "{wanted}".', values),
            selection_changed: () => t('voice.cast.note.selection_changed', 'The narrator selection of {name} is now "{shown}" (it was "{previous}").', values),
            version_replaced: () => t('voice.cast.note.version_replaced', 'The saved version {version} of {name} now comes from the cast. The one that had this name stays as {kept}.', values),
            versions_moved: () => t('voice.cast.note.versions_moved', 'The narrator selection "{shown}" chooses among the saved versions of {name}. So that it chooses from the cast\'s, these versions of the book are now saved candidates: {versions}.', values),
            versions_moved_changes: () => t('voice.cast.note.versions_moved_changes', 'The narrator selection "{shown}" chooses among the saved versions of {name}. So that it chooses from the cast\'s, these versions of the book are now saved candidates: {versions}. The voice changes that used them are removed.', values),
            states_chosen: () => t('voice.cast.note.states_chosen', 'The character states of {name} stay in this book, and the narrator selection "{shown}" also chooses among them.', values),
            changes_stay: () => t('voice.cast.note.changes_stay', 'The voice changes of this book stay. They use these saved versions: {versions}.', values),
            states_stay: () => t('voice.cast.note.states_stay', 'The character states of {names} keep their own voices.', values),
            labels_busy: () => t('voice.cast.note.labels_busy', "Voices from cast '{cast}' were applied, but learned character labels could not be saved because the voice library is busy. Confirm the character mappings when applying this cast to another book.", values),
            labels_failed: () => t('voice.cast.note.labels_failed', "Voices from cast '{cast}' were applied, but learned character labels could not be saved. {reason}", values),
            labels_failed_log: () => t('voice.cast.note.labels_failed_log', "Voices from cast '{cast}' were applied, but learned character labels could not be saved. Check the server log.", values),
            members_damaged: () => t('voice.cast.note.members_damaged', 'These saved voices are damaged, so they were left out: {members}. Remove them on the Voices tab, then save them again.', values),
            book_left_out: () => t('voice.cast.note.book_left_out', "Book '{book}' was left out: {reason}", values),
        };
        const name = item.message_key.split('.').pop();
        return Object.hasOwn(notes, name) ? notes[name]() : item.detail;
    }
    // The `warnings` of a match or an apply, in the language of the page. `warning_items` has the same order.
    function getCastNotes(answer) {
        return (answer?.warnings || []).map((english, index) => {
            const item = answer.warning_items?.[index];
            return item?.detail === english ? formatCastNote(item) : english;
        });
    }
    async function reviewCollection() {
        const cast = el('collection').value;
        if (!cast) { showToast(t('casting.saved.choose', 'Choose a saved cast first.'), 'info'); return; }
        const epoch = ++s.collectionEpoch;
        const current = () => epoch === s.collectionEpoch && cast === el('collection').value;
        const panel = el('collection-review'); panel.replaceChildren(node('p', t('casting.saved.matching', 'Matching active book...')));
        try {
            await loadCollections();
            if (!current()) { return; }
            const matched = await API.post('/api/voice_library/match', {name: cast});
            if (!current()) { return; }
            const snapshot = await API.get('/api/voice_config/snapshot');
            if (!current()) { return; }
            if (snapshot.book_token !== matched.book_token) { throw new Error(t('safety.casting.book_changed', 'The active book changed; review the saved cast again.')); }
            const pool = new Map(s.shared.map(member => [member.key, member]));
            for (const member of (s.collections.find(item => item.name === cast)?.members || [])) {
                if (!member.generic || member.book_id === snapshot.book_id) { pool.set(member.key, member); }
            }
            // The server names the damaged voices in a warning, and it refuses to apply one.
            // Its own choices are the voices that the token names. The lists above are from an earlier read (#4744).
            const choices = matched.choices?.map(({key, name}) => [key, name])
                ?? [...pool].filter(([, member]) => !member.damaged).map(([key, member]) => [key, member.name]);
            const getNote = warning => {
                const note = node('div', warning, 'alert alert-warning py-1 px-2 small mt-1 mb-0');
                note.setAttribute('role', 'status');
                return note;
            };
            const rows = [], table = node('table', undefined, 'table table-sm');
            const head = node('tr'); head.append(node('th', t('casting.saved.character', 'Character')), node('th', t('casting.saved.voice-column', 'Saved cast voice (skip unless confirmed)'))); table.append(head);
            for (const proposal of matched.proposals) {
                const row = node('tr'); row.append(node('td', proposal.character));
                const cell = node('td');
                const target = select([['', t('casting.saved.skip', 'Skip')], ...choices],
                    proposal.match?.key || '', t('casting.saved.voice-aria', 'Saved cast voice for {character}', {character: proposal.character}), () => {});
                rows.push({character: proposal.character, target}); cell.append(target);
                if (proposal.match && !proposal.match.exact) { cell.append(node('span', t('safety.casting.fuzzy_guess', 'Fuzzy guess: review'), 'badge bg-warning text-dark')); }
                row.append(cell); table.append(row);
            }
            const apply = button(t('casting.saved.apply', 'Apply reviewed mappings'), 'btn btn-sm btn-success', async () => {
                const mapping = Object.fromEntries(rows.filter(row => row.target.value).map(row => [row.character, row.target.value]));
                if (!Object.keys(mapping).length) { showToast(t('casting.saved.choose-mapping', 'Choose at least one mapping.'), 'info'); return; }
                apply.disabled = true;
                try {
                    if (!await showConfirm(formatUiSafetyText('safety.casting.replace_voices', 'Replace voices for the selected characters in the active book? Their saved candidates are kept. The voice each one has now joins them, unless it is a preset without a persona or any typed text.'),
                        {title: t('casting.saved.apply-title', 'Apply saved cast?'), actionLabel: t('casting.saved.apply', 'Apply reviewed mappings')})) { return; }
                    if (!current()) { return; }
                    const result = await API.post('/api/voice_library/apply', {cast, mapping, book_token: matched.book_token,
                        ...(matched.library_token && {library_token: matched.library_token})});
                    const warnings = getCastNotes(result);
                    // The notes stay in the panel, as on the Voices tab. A toast closes before they can be read.
                    if (current()) {
                        panel.replaceChildren(node('p', result.count === 1 ? t('casting.saved.applied.one', 'Applied {count} voice.', {count: result.count}) : t('casting.saved.applied.many', 'Applied {count} voices.', {count: result.count})),
                            ...warnings.map(getNote));
                    } else {
                        for (const warning of warnings) { showToast(warning, 'warning', 10000); }
                    }
                    if (current() && typeof loadVoices === 'function') { await loadVoices(); }
                } catch (error) {
                    if (error?.messageKey === 'safety.voice.cast_changed_apply' && current()) {
                        // This review can never be applied again, so only a new one is possible.
                        panel.replaceChildren(getNote(t('safety.casting.cast_changed_apply', 'The cast or book changed. Select Review saved cast for active book again before submitting these matches.')));
                    }
                    showActionError(t('casting.saved.apply-action', 'Apply collection'), error);
                }
                finally { apply.disabled = false; }
            });
            panel.replaceChildren(...getCastNotes(matched).map(getNote), table, apply);
        } catch (error) {
            if (current()) { panel.replaceChildren(node('p', t('casting.saved.match-failed', 'Could not match this collection. Try again.'), 'text-warning')); showActionError(t('casting.saved.review-action', 'Review collection'), error); }
        }
    }

    // ---- actions ----
    function isPlainObject(value) {
        if (!value || typeof value !== 'object' || Array.isArray(value)) { return false; }
        const proto = Object.getPrototypeOf(value);
        return (proto === null || Object.getPrototypeOf(proto) === null)
            && !(Symbol.toStringTag in value)
            && !(Symbol.iterator in value);
    }
    async function saveMark(voice, patch) {
        if (!voice || !voice.id) { return {ok: false}; }
        if (s.research) { return s.research.saveMark(voice, patch); }
        const voiceId = voice.id;
        const epoch = s.epoch;
        const seq = (s.markSeq.get(voiceId) || 0) + 1;
        s.markSeq.set(voiceId, seq);
        try {
            const result = await API.post('/api/casting/marks', {voice_id: voiceId, ...patch, expected_lifecycle: lifecycleOf(voiceId)});
            if (epoch !== s.epoch || s.markSeq.get(voiceId) !== seq) { return {ok: false, stale: true}; }
            if (!result || !isPlainObject(result.mark)) {
                throw new Error('Unexpected casting mark response.');
            }
            s.marks[voiceId] = result.mark;
            render();
            if (s.review) { renderReview(); }
            return {ok: true};
        } catch (error) {
            if (epoch !== s.epoch || s.markSeq.get(voiceId) !== seq) { return {ok: false, stale: true}; }
            showActionError(t('casting.action.save-mark', 'Save casting mark'), error, t('casting.recovery.reload', 'Reload the casting library and try again.'));
            render();
            return {ok: false, error};
        }
    }
    async function loadSpeakers() {
        const request = ++s.speakerRequest, epoch = s.epoch, selection = window._bookSelectionEpoch;
        const book = typeof currentBookFilename === 'string' ? currentBookFilename : '';
        const current = () => request === s.speakerRequest && epoch === s.epoch
            && selection === window._bookSelectionEpoch
            && book === (typeof currentBookFilename === 'string' ? currentBookFilename : '');
        try {
            const snapshot = await API.get('/api/voice_config/snapshot');
            if (!current()) { return null; }
            s.speakers = (snapshot.voices || []).map(v => v.name).filter(n => typeof n === 'string');
            return snapshot;
        } catch (error) {
            if (!current()) { return null; }
            s.speakers = [];
            return null;
        }
    }
    async function castVoice(voice, speaker, control) {
        if (!speaker) { showToast(t('casting.error.choose-character', 'Choose a character first.'), 'info'); return; }
        if (lifecycleOf(voice.id) === 'trashed') { showToast(t('safety.casting.restore_before_use', 'Restore this voice from Trash before using it.'), 'warning'); return; }
        if (lifecycleOf(voice.id) === 'deleted') { showToast(t('casting.error.deleted', 'This voice was permanently deleted from the catalogue.'), 'warning'); return; }
        control.disabled = true;
        try {
            if (!await showConfirm(formatUiSafetyText('safety.casting.use_voice', 'Use {voice} ({book}) for {speaker}? {speaker}\'s current voice is kept as a saved candidate.', {voice: voice.name, book: voice.book_id, speaker}),
                                   {title: t('casting.use.title', 'Use this voice?'), actionLabel: t('casting.use.action', 'Use voice')})) { return; }
            const snapshot = await loadSpeakers();
            if (!snapshot || !s.speakers.includes(speaker)) { throw new Error(t('casting.error.speaker-gone', '{speaker} is no longer in the active book. Reload and try again.', {speaker})); }
            const token = snapshot.book_token;
            const built = await API.get(`/api/casting/clone_config?voice_id=${encodeURIComponent(voice.id)}&speaker=${encodeURIComponent(speaker)}`);
            if (lifecycleOf(voice.id) !== 'active') {
                showToast(t('safety.casting.restore_before_use_library', 'Restore this voice before using it from the casting library.'), 'warning');
                return;
            }
            const candidate = 'casting-' + Date.now().toString(36) + '-' + Math.random().toString(36).slice(2, 8);
            const base = `/api/voices/${encodeURIComponent(speaker)}/candidates`;
            await API.post(base, {candidate_id: candidate, config: built.config, book_token: token});
            await API.post(`${base}/${encodeURIComponent(candidate)}/select`, {book_token: token});
            showToast(t('casting.use.done', '{speaker} now uses {voice}. The previous voice is kept as a saved candidate in the Voices step.', {speaker, voice: voice.name}), 'success');
        } catch (error) {
            showActionError(t('casting.use.action', 'Use voice'), error, t('casting.use.recovery', 'Reload the Voices step and the casting library, then try again.'));
        } finally {
            control.disabled = lifecycleOf(voice.id) !== 'active' || !voice.audio_present || !s.speakers.length;
        }
    }
    function stopPlayback() {
        if (s.playing) { s.playing.audio.pause?.(); s.playing.button?.replaceChildren(node('i', undefined, 'fas fa-play')); }
        s.playing = null;
        playbackStatus('');
    }
    function haltAudio() {
        s.playToken++;
        if (s.timer !== null) { clearTimeout(s.timer); s.timer = null; }
        stopPlayback();
    }
    function togglePlay(voice, playButtonEl) {
        const same = s.playing && s.playing.id === voice.id;
        if (s.queue) { stopQueuePlayback(); }
        haltAudio();
        if (same || !voice.audio_present || typeof Audio === 'undefined') { return; }
        const token = s.playToken;
        const audio = new Audio(previewUrl(voice.preview_url));
        if (typeof stopDesignedVoicePlayback === 'function') { stopDesignedVoicePlayback(audio); }
        window._designedPlaybackAudio = audio;
        s.playing = {id: voice.id, audio, button: playButtonEl};
        playbackStatus(t('casting.play.playing', 'Playing {name}', {name: voice.name}));
        playButtonEl?.replaceChildren(node('i', undefined, 'fas fa-stop'));
        audio.addEventListener('ended', () => {
            if (token !== s.playToken) { return; }
            if (s.playing?.audio === audio) { stopPlayback(); }
        });
        audio.play().catch(error => {
            if (token !== s.playToken) { return; }
            stopPlayback(); showActionError(t('casting.play.action', 'Play voice'), error);
        });
    }
    function stopQueuePlayback() {
        s.queue = null;
        haltAudio();
        const playAllButton = el('play-all');
        if (playAllButton) { playAllButton.textContent = t('casting.play-all', 'Play all'); }
    }
    function audioVoices() {
        return visible().filter(v => v.audio_present);
    }
    function startQueueItem() {
        const q = s.queue;
        if (!q) { return; }
        if (q.index < 0) { q.index = 0; }
        if (q.index >= q.list.length) { stopQueuePlayback(); return; }
        if (typeof Audio === 'undefined') {
            stopQueuePlayback();
            showToast(t('casting.error.no-audio-support', 'This browser cannot play preview audio.'), 'info');
            return;
        }
        const voice = q.list[q.index];
        haltAudio();
        const token = s.playToken;
        const audio = new Audio(previewUrl(voice.preview_url));
        if (typeof stopDesignedVoicePlayback === 'function') { stopDesignedVoicePlayback(audio); }
        window._designedPlaybackAudio = audio;
        s.playing = {id: voice.id, audio, button: null};
        playbackStatus(t('casting.play.queue', 'Playing {name} ({index} of {count})', {name: voice.name, index: q.index + 1, count: q.list.length}));
        audio.addEventListener('pause', () => {
            if (!audio.ended && token === s.playToken && s.queue === q) { stopQueuePlayback(); }
        });
        audio.addEventListener('error', () => {
            if (token !== s.playToken || s.queue !== q) { return; }
            stopQueuePlayback();
            showToast(t('safety.casting.playback_failed', 'Preview playback failed. The queue has stopped.'), 'warning');
        });
        audio.addEventListener('ended', () => {
            if (token !== s.playToken || s.queue !== q) { return; }
            advanceQueue(1);
        });
        audio.play().then(() => {
            if (token !== s.playToken || s.queue !== q) { return; }
            if (s.playFull) { return; }
            s.timer = setTimeout(() => {
                if (token !== s.playToken || s.queue !== q) { return; }
                s.timer = null;
                advanceQueue(1);
            }, Math.max(1, Math.min(120, s.playSeconds)) * 1000);
        }).catch(error => {
            if (token !== s.playToken || s.queue !== q) { return; }
            stopQueuePlayback();
            showActionError(t('casting.play.action', 'Play voice'), error);
        });
    }
    function advanceQueue(delta) {
        if (!s.queue) { return; }
        s.queue.index += delta;
        if (s.queue.index >= s.queue.list.length) { stopQueuePlayback(); return; }
        if (s.queue.index < 0) { s.queue.index = 0; }
        startQueueItem();
    }
    function playAll() {
        if (s.queue) { stopQueuePlayback(); return; }
        const list = audioVoices();
        if (!list.length) { showToast(t('casting.play.none', 'No voices with audio match these filters.'), 'info'); return; }
        s.queue = {list, index: 0};
        const playAllButton = el('play-all');
        if (playAllButton) { playAllButton.textContent = t('casting.play.stop', 'Stop'); }
        startQueueItem();
    }
    function playRandom() {
        const list = audioVoices();
        if (!list.length) { showToast(t('casting.play.none', 'No voices with audio match these filters.'), 'info'); return; }
        stopQueuePlayback();
        s.queue = {list, index: Math.floor(Math.random() * list.length)};
        const playAllButton = el('play-all');
        if (playAllButton) { playAllButton.textContent = t('casting.play.stop', 'Stop'); }
        startQueueItem();
    }
    function setPlaybackConfig(seconds, full) {
        const value = Number(seconds);
        s.playSeconds = Number.isFinite(value) && value >= 1 && value <= 120 ? Math.round(value) : 8;
        s.playFull = Boolean(full);
        stopQueuePlayback();
    }

    // ---- review ----
    function isEditableTarget(target) {
        let current = target;
        let checkContentEditable = true;
        const seen = new Set();
        while (current && typeof current === 'object' && !seen.has(current)) {
            seen.add(current);
            const tag = String(current.tagName || '').toLowerCase();
            if (tag === 'input' || tag === 'select' || tag === 'textarea') { return true; }
            const role = typeof current.getAttribute === 'function'
                ? String(current.getAttribute('role') || '').trim().toLowerCase()
                : String(current.role || '').trim().toLowerCase();
            if (role === 'textbox' || role === 'searchbox' || role === 'combobox' || role === 'spinbutton') { return true; }
            if (checkContentEditable) {
                if (typeof current.isContentEditable === 'boolean') {
                    if (current.isContentEditable) { return true; }
                    checkContentEditable = false;
                } else {
                    const attr = typeof current.getAttribute === 'function' ? current.getAttribute('contenteditable') : null;
                    const raw = attr !== null && attr !== undefined ? attr : current.contentEditable;
                    if (raw === true) { return true; }
                    if (typeof raw === 'string') {
                        const value = raw.trim().toLowerCase();
                        if (value === '' || value === 'true' || value === 'plaintext-only') { return true; }
                        if (value === 'false') { checkContentEditable = false; }
                    }
                }
            }
            if (!current.parentElement && !current.parentNode && typeof current.closest === 'function') {
                if (current.closest('input, select, textarea, [role="textbox"], [role="searchbox"], [role="combobox"], [role="spinbutton"]')) {
                    return true;
                }
                if (checkContentEditable && current.closest('[contenteditable=""], [contenteditable="true"], [contenteditable="plaintext-only"]')) {
                    return true;
                }
            }
            current = current.parentElement || current.parentNode || null;
        }
        return false;
    }
    function matchesControlAncestor(target, tags, roles, selector) {
        let current = target;
        const seen = new Set();
        while (current && typeof current === 'object' && !seen.has(current)) {
            seen.add(current);
            const tag = String(current.tagName || '').toLowerCase();
            if (tags.includes(tag)) { return true; }
            const role = typeof current.getAttribute === 'function'
                ? String(current.getAttribute('role') || '').trim().toLowerCase()
                : String(current.role || '').trim().toLowerCase();
            if (roles.includes(role)) { return true; }
            if (!current.parentElement && !current.parentNode && typeof current.closest === 'function'
                && current.closest(selector)) {
                return true;
            }
            current = current.parentElement || current.parentNode || null;
        }
        return false;
    }
    function renderReview() {
        const r = s.review;
        if (!r) { return; }
        const voice = r.list[r.index];
        if (!voice) { return; }
        const mark = markOf(s.marks, voice.id), body = el('review-body');
        const head = node('div', undefined, 'mb-2');
        const knownStatus = STATUSES.includes(mark.status) ? mark.status : null;
        head.append(
            node('span', voice.book_id, 'badge bg-secondary me-2'),
            node('span', knownStatus ? statusLabel(knownStatus) : t('casting.status.unknown', 'Unknown status'),
                'badge ' + (knownStatus ? STATUS_CLASS[knownStatus] : 'bg-secondary')));
        body.replaceChildren(head, node('h3', voice.name, 'mb-2'), tagBadges(voice, '', mark),
                             node('p', voice.description || t('casting.voice.no-description', 'No description.'), 'mb-2'));
        if (voice.ref_text) { body.append(node('p', '“' + voice.ref_text + '”', 'text-muted fst-italic')); }
        if (!voice.audio_present) { body.append(node('p', t('casting.voice.no-preview', 'This voice has no preview audio'), 'text-warning small')); }
        el('review-notes').value = mark.notes;
        el('review-position').textContent = t('casting.review.position', '{index} of {count}', {index: r.index + 1, count: r.list.length});
        const done = r.list.filter(v => markOf(s.marks, v.id).status !== 'unreviewed').length;
        // Ticks: the review texture, shared with the Script tab's review bar
        // (#2042). The renderer owns the fill width and the aria values.
        const reviewed = r.list.length ? done / r.list.length : 0;
        renderTexturedProgress(el('review-progress'), {
            fraction: reviewed,
            label: '',
            valueText: `${Math.round(100 * reviewed)}%`,
        });
        el('review-prev').disabled = r.index === 0;
        el('review-next').disabled = r.index >= r.list.length - 1;
    }
    function moveReview(delta) {
        if (!s.review) { return; }
        stopPlayback();
        const nextIndex = Math.max(0, Math.min(s.review.list.length - 1, s.review.index + delta));
        if (nextIndex !== s.review.index) {
            s.review.index = nextIndex;
            s.review.step = (s.review.step || 0) + 1;
        }
        renderReview();
    }
    async function reviewStatus(value) {
        const review = s.review;
        if (!review || review.inFlightToken) { return {ok: false, busy: Boolean(review && review.inFlightToken)}; }
        const voice = review.list[review.index];
        if (!voice) { return {ok: false}; }
        const index = review.index, step = review.step || 0, epoch = s.epoch;
        const token = (review.saveToken || 0) + 1;
        review.saveToken = token;
        review.inFlightToken = token;
        try {
            const result = await saveMark(voice, {status: value});
            if (!result || !result.ok) { return result || {ok: false}; }
            if (s.review !== review || s.epoch !== epoch || review.index !== index || (review.step || 0) !== step) {
                return {ok: true, advanced: false};
            }
            if (review.index < review.list.length - 1) {
                moveReview(1);
                return {ok: true, advanced: true};
            }
            return {ok: true, advanced: false};
        } catch (error) {
            return {ok: false, error};
        } finally {
            if (review.inFlightToken === token) { review.inFlightToken = 0; }
        }
    }
    function openReview() {
        const list = visible();
        if (!list.length) { showToast(t('casting.results.none', 'No voices match these filters.'), 'info'); return; }
        const firstOpen = list.findIndex(v => markOf(s.marks, v.id).status === 'unreviewed');
        s.review = {list, index: firstOpen < 0 ? 0 : firstOpen, step: 0, saveToken: 0, inFlightToken: 0};
        renderReview();
        const modal = el('review-modal');
        if (window.bootstrap?.Modal) { window.bootstrap.Modal.getOrCreateInstance(modal).show(); }
    }
    function onReviewKey(event) {
        if (!s.review || !event || event.defaultPrevented || event.isComposing || event.keyCode === 229) { return; }
        if (event.ctrlKey || event.metaKey || event.altKey) { return; }
        if (isEditableTarget(event.target)) { return; }
        const key = String(event.key || '').toLowerCase();
        // Space activates a focused control natively; only play when focus is elsewhere (#1806).
        if (key === ' ' && matchesControlAncestor(
            event.target,
            ['button', 'a', 'summary', 'audio', 'video'],
            ['button', 'link', 'slider', 'checkbox', 'radio', 'switch', 'menuitem', 'tab'],
            'button, a, summary, audio, video, [role="button"], [role="link"], [role="slider"], [role="checkbox"], [role="radio"], [role="switch"], [role="menuitem"], [role="tab"]')) {
            return;
        }
        if (key === 's' || key === 'c' || key === 'r') {
            if (event.repeat) { return; }
            event.preventDefault?.();
            const nextStatus = key === 's' ? 'shortlist' : key === 'c' ? 'callback' : 'reject';
            void reviewStatus(nextStatus);
            return;
        }
        if (key === 'arrowright' || key === 'arrowleft') {
            if (event.shiftKey || matchesControlAncestor(
                event.target,
                ['audio', 'video'],
                ['slider', 'tab', 'menuitem', 'radio'],
                'audio, video, [role="slider"], [role="tab"], [role="menuitem"], [role="radio"]')) {
                return;
            }
            event.preventDefault?.();
            moveReview(key === 'arrowright' ? 1 : -1);
            return;
        }
        if (key === ' ') {
            if (event.shiftKey || event.repeat) { return; }
            const voice = s.review.list[s.review.index];
            if (!voice) { return; }
            event.preventDefault?.();
            togglePlay(voice, null);
        }
    }

    function rerender() {
        s.shown = PAGE;
        if (s.research) { s.research.filtersChanged(); } else { stopQueuePlayback(); }
        render();
    }
    function createResearch() {
        if (s.research || !window.CastingResearch || typeof window.CastingResearch.create !== 'function') { return; }
        s.research = window.CastingResearch.create({
            state: () => s,
            visible,
            render,
            renderFilters,
            labels: {status: statusLabel, priority: priorityLabel},
            helpers: {markOf: id => markOf(s.marks, id), fieldValues, countValues, customTagBadge},
            getMark: id => markOf(s.marks, id),
            getModeVoices,
            lifecycleOf,
            confirm: (message, optionsList) => typeof showConfirm === 'function'
                ? showConfirm(message, optionsList) : Promise.resolve(false),
            stopPlayback: stopQueuePlayback,
            afterSave: () => { if (s.review) { renderReview(); } },
            playback: {seconds: () => s.playSeconds, full: () => s.playFull, set: setPlaybackConfig,
                       next: () => advanceQueue(1), prev: () => advanceQueue(-1), stop: stopQueuePlayback,
                       random: playRandom},
        });
        s.research.mount();
    }
    function bind() {
        if (s.bound) { return; }
        s.bound = true;
        createResearch();
        for (const id of ['search']) { el(id).addEventListener('input', rerender); }
        for (const id of ['book', 'gender', 'age', 'status', 'sort', 'health']) { el(id).addEventListener('change', rerender); }
        el('create-collection').addEventListener('click', createCollection);
        el('match-collection').addEventListener('click', reviewCollection);
        el('collection').addEventListener('change', () => { s.collectionEpoch++; el('collection-review').replaceChildren(); });
        el('refresh').addEventListener('click', () => window.loadCastingLibrary());
        el('more').addEventListener('click', () => { if (!s.research) { s.shown += PAGE; render(); } });
        el('clear').addEventListener('click', () => {
            el('search').value = ''; for (const id of ['book', 'gender', 'age', 'status']) { el(id).value = ''; }
            el('health').value = ''; s.variant = ''; s.chips.clear();
            if (s.research) { s.research.clearFilters(); }
            rerender();
        });
        for (const [id, view] of [['view-cards', 'cards'], ['view-table', 'table']]) {
            el(id).addEventListener('click', () => {
                s.view = view;
                el('view-cards').className = 'btn btn-outline-secondary' + (view === 'cards' ? ' active' : '');
                el('view-table').className = 'btn btn-outline-secondary' + (view === 'table' ? ' active' : '');
                el('view-cards').setAttribute('aria-pressed', String(view === 'cards'));
                el('view-table').setAttribute('aria-pressed', String(view === 'table'));
                render();
            });
        }
        el('play-all').addEventListener('click', playAll);
        el('review').addEventListener('click', openReview);
        el('review-prev').addEventListener('click', () => moveReview(-1));
        el('review-next').addEventListener('click', () => moveReview(1));
        el('review-play').addEventListener('click', () => {
            const voice = s.review && s.review.list[s.review.index];
            if (voice) { togglePlay(voice, null); }
        });
        el('review-save-notes').addEventListener('click', () => {
            const voice = s.review && s.review.list[s.review.index];
            if (voice) { void saveMark(voice, {notes: el('review-notes').value}); }
        });
        for (const b of el('review-modal').querySelectorAll('[data-casting-status]')) {
            b.addEventListener('click', () => { void reviewStatus(b.dataset.castingStatus); });
        }
        el('review-modal').addEventListener('keydown', onReviewKey);
        el('review-modal').addEventListener('hidden.bs.modal', () => { stopQueuePlayback(); s.review = null; });
        document.addEventListener?.('visibilitychange', () => { if (document.hidden) { stopQueuePlayback(); } });
        window.addEventListener?.('pagehide', () => stopQueuePlayback());
        const tab = document.getElementById('casting-tab');
        if (tab && typeof MutationObserver === 'function') {
            const observer = new MutationObserver(() => {
                if (tab.hidden || tab.style.display === 'none') { stopQueuePlayback(); }
            });
            observer.observe(tab, {attributes: true, attributeFilter: ['style', 'hidden']});
        }
    }

    window.loadCastingLibrary = async () => {
        bind();
        const epoch = ++s.epoch;
        s.markSeq.clear();
        if (s.review) { s.review.inFlightToken = 0; }
        stopQueuePlayback();
        if (s.research) { s.research.beforeLoad(); }
        s.collectionEpoch++; el('collection-review').replaceChildren();
        loadStatus('');
        try {
            const [library] = await Promise.all([API.get('/api/casting/voices'), loadSpeakers(), loadCollections().catch(error => {
                if (epoch === s.epoch) { showActionError(t('casting.load.collections', 'Load collections'), error); }
            })]);
            if (epoch !== s.epoch) { return; }
            s.voices = library.voices || [];
            s.marks = library.marks || {};
            if (s.mode !== 'active' && s.mode !== 'trashed') { s.mode = 'active'; }
            s.skipped = library.skipped || [];
            if (s.skipped.length) { loadStatus(s.skipped.length === 1 ? t('casting.skipped.unreadable.one', '{count} voice folder could not be read and is not shown.', {count: s.skipped.length}) : t('casting.skipped.unreadable.many', '{count} voice folders could not be read and are not shown.', {count: s.skipped.length})); }
            renderFilters();
            if (s.research) { s.research.afterLoad(library); }
            render();
        } catch (error) {
            if (epoch !== s.epoch) { return; }
            loadStatus(t('casting.load.failed', 'The casting library could not be loaded. Check that Alexandria is still running, then use Refresh.'));
            showActionError(t('casting.load.action', 'Load casting library'), error);
        }
    };
    // ---- The old voice after a rebuilt cast list renames or separates a character (#3777) ----
    const earlierVoicesPanel = node('div');
    let earlierVoicesRequest = 0;
    async function giveEarlierVoice(offer, speaker, bookToken, control) {
        control.disabled = true;
        try {
            if (typeof flushVoiceSaves === 'function') { await flushVoiceSaves(); }
            await API.post('/api/voice_library/earlier_voices/apply', {book_token: bookToken, name: offer.name, speaker});
            showToast(t('voice.earlier.done', '{speaker} now has the voice and persona of {name}.', {speaker, name: offer.name}), 'success');
        } catch (error) {
            showActionError(t('voice.earlier.action', 'Give the old voice'), error);
        } finally { control.disabled = false; }
        try {
            if (typeof loadVoices === 'function') { await loadVoices(); }
        } catch (error) {
            showActionError(t('voice.reload_failed', 'Voice reload failed'), error);
        }
        await loadEarlierVoices();
    }
    function getEarlierVoiceNote(offer, bookToken) {
        const note = node('div', undefined, 'alert alert-info py-2 px-3 small mb-2');
        const values = {name: offer.name, speakers: offer.speakers.join(', ')};
        // Not a plural pair: Japanese and Chinese also need two sentences here, "that character" and "one of them".
        note.append(node('p', offer.speakers.length === 1
            ? t('voice.earlier.intro.single', '{name} has a voice but no lines in this script. The cast list connects {name} with {speakers}, who has no voice yet. You can give that character the voice and persona of {name}.', values)
            : t('voice.earlier.intro.several', '{name} has a voice but no lines in this script. The cast list connects {name} with {speakers}, who have no voice yet. You can give one of them the voice and persona of {name}.', values), 'mb-1'));
        if (offer.persona) { note.append(node('p', '“' + offer.persona + '”', 'mb-1')); }
        for (const speaker of offer.speakers) {
            const give = button(t('voice.earlier.give', 'Give to {speaker}', {speaker}), 'btn btn-sm btn-outline-primary me-2 mb-1', () => giveEarlierVoice(offer, speaker, bookToken, give));
            note.append(give);
        }
        return note;
    }
    async function loadEarlierVoices() {
        const request = ++earlierVoicesRequest;
        let answer = {offers: []};
        try {
            answer = await API.get('/api/voice_library/earlier_voices');
        } catch (error) {
            console.warn('Could not check for the voices of old names:', error);  // the page works without this help
        }
        if (request !== earlierVoicesRequest) { return; }
        earlierVoicesPanel.replaceChildren(...answer.offers.map(offer => getEarlierVoiceNote(offer, answer.book_token)));
    }
    // The cards are drawn again after a change of the book, its script or its voices.
    const voiceList = document.querySelector('#voices-list');
    if (voiceList && typeof MutationObserver === 'function') {
        voiceList.before(earlierVoicesPanel);
        new MutationObserver(() => { void loadEarlierVoices(); }).observe(voiceList, {childList: true});
    }
    window.CastingLibrary = {parseQuery, filterVoices, countValues, sortVoices, markOf, previewUrl, onReviewKey, getModeVoices, lifecycleOf, getCastNotes,
                             getNameKey, getNameGroups, getHealthCounts, getCoverage, chipKey, chipPair,
                             state: () => s};
})();
