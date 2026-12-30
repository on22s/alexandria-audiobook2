// The real page code for the notes of a cast (#3748) and for the voices of old names (#3777), on the shared test DOM.
// This is not browser QA. stdin: {locale, notes, match, apply, tab, offers} -> stdout: what the page shows and sends.
const fs = require('fs'), path = require('path');
const root = path.resolve(__dirname, '../..'), read = file => fs.readFileSync(path.join(root, file), 'utf8');
const dom = read('app/tests/speaker_review_ui_fixture.js');
const {makeWindow} = new Function('require', dom.slice(0, dom.indexOf('\nconst root=process.argv[2]')) + '\nreturn {makeWindow};')(require);
const html = read('app/static/index.html'), core = require('./frontend_source.cjs').readCoreSource();
const cut = (text, start, end) => {
    const from = text.indexOf(start), to = text.indexOf(end, from);
    if (from < 0 || to < 0) { throw new Error('missing: ' + start); }
    return text.slice(from, to);
};
const settle = async () => { for (let i = 0; i < 12; i++) { await new Promise(resolve => setImmediate(resolve)); } };
const input = JSON.parse(fs.readFileSync(0, 'utf8'));

(async () => {
    const w = makeWindow('<section>' + '<div id="voices-list"></div>' + cut(html, '<select class="form-select" id="narrator-strategy"', '</select>')
        + '</select></section>' + cut(html, '<div id="casting-tab"', '<!-- Preparer Tab -->'));
    const find = w.document.querySelector, list = find('#voices-list'), sent = [], toasts = [], errors = [], logs = [];
    w.document.querySelector = selector => {
        const option = selector.match(/^#narrator-strategy option\[value="(\w+)"\]$/);
        return option ? find('#narrator-strategy').children.find(item => item.attrs.value === option[1]) ?? null : find(selector);
    };
    list.before = panel => { list.parentElement.children.unshift(panel); panel.parentElement = list.parentElement; };
    let redraw;
    w.MutationObserver = class { constructor(callback) { redraw = callback; } observe(target, options) { sent.push(['observe', target.id, options]); } takeRecords() { return []; } };
    w.console = {...console, warn: (...parts) => logs.push(parts.map(String).join(' '))};
    w.Audio = class { addEventListener() {} pause() {} };
    w.showToast = (message, kind) => toasts.push([kind, message]);
    w.showActionError = (action, error) => errors.push([action, String(error?.message || error)]);
    w.showConfirm = async () => true;
    w.stopDesignedVoicePlayback = () => {};
    w.flushVoiceSaves = async () => { sent.push(['flush']); };
    w.loadVoices = async () => { sent.push(['reload']); if (input.reloadFails) { throw new Error('No reload.'); } };
    const offers = [...(input.offers || [])];
    w.API = {
        get: async url => {
            if (url === '/api/voice_library/earlier_voices') {
                const answer = offers.shift();
                await new Promise(resolve => setImmediate(resolve));
                if (!answer) { throw new Error('offline'); }
                if (answer.slow) { await settle(); }
                return answer;
            }
            if (url === '/api/voice_config/snapshot') { return {book_token: input.match.book_token, voices: []}; }
            if (url === '/api/voice_library') { return {casts: [{name: 'series', members: [{key: 'anna', name: 'Anna'}]}], shared: []}; }
            return {voices: [], marks: {}, skipped: []};
        },
        post: async (url, body) => {
            sent.push([url, body]);
            if (url === '/api/voice_library/match') { return input.match; }
            if (url === '/api/voice_library/apply') { return input.apply; }
            if (input.refused) { throw new Error(input.refused); }
            return {status: 'applied'};
        },
    };
    w.eval(read('app/static/js/app-i18n.js'));
    w.eval(cut(core, 'function formatServerValues(', 'function setFieldFeedback('));
    w.eval(cut(core, '// --- Textured progress bars (#2042) ---', '// --- End textured progress bars ---'));
    w.eval(read('app/static/js/app-casting-labels.js'));
    w.eval(read('app/static/js/app-casting.js'));
    if (input.locale !== 'en') {
        const {_meta, ...messages} = JSON.parse(read('app/static/i18n/ui.' + input.locale + '.json'));
        w.messages = {meta: {review_status: {}}, messages};
        w.eval('uiCatalogs.set(' + JSON.stringify(input.locale) + ', messages)');
        await w.applyUiLocale(input.locale);
        for (const option of find('#narrator-strategy').querySelectorAll('option')) { option.textContent = messages[option.attrs['data-i18n']]; }
    }
    const answer = {};
    if (input.notes) { answer.notes = w.CastingLibrary.getCastNotes(input.notes); }
    if (input.match) {
        const get = id => w.document.getElementById('casting-' + id);
        const shown = () => get('collection-review').querySelectorAll('[role="status"]').map(note => note.textContent);
        await w.loadCastingLibrary(); await settle();
        get('collection').value = 'series'; get('match-collection').click(); await settle();
        answer.review = shown();
        get('collection-review').querySelector('button').click(); await settle();
        answer.result = shown();
    }
    if (input.tab) {
        // The Voices tab writes its panel and its status as HTML text, so these two parts only keep the text.
        const panel = {innerHTML: '', querySelector: () => panel}, status = {innerHTML: ''}, submit = {};
        const parts = {'cast-panel': panel, 'cast-status': status, 'series-cast-card': {open: true},
            'btn-cast-apply-submit': submit, 'btn-cast-apply-bulk-submit': submit};
        const getNotes = part => [...part.innerHTML.matchAll(/<div class="alert alert-warning [^"]*mb-0">(.*?)<\/div>/g)].map(note => note[1]);
        w.document.getElementById = id => parts[id] ?? null;
        w.document.querySelectorAll = () => [{dataset: {name: 'one', char: 'ANNA'}}];
        w.document.querySelector = () => ({value: 'anna'});
        w.refreshVoiceMetadata = async () => {};
        w.API.post = async url => {
            const name = url.split('/').pop();
            if (input.leave && name.startsWith('apply')) { w._selectedCast = 'another'; }  // the user opens another cast during a save
            return input.tab[name];
        };
        w.CSS = {escape: String};
        Object.assign(w, {_selectedCast: 'series', currentBookFilename: 'one', _voiceSaveSnapshot: {}});
        w.eval(cut(core, 'function escapeHtml(', '\n        }\n') + '}');
        w.eval(read('app/static/js/app-eris-cast-series.js'));
        await w.openCastApply(); answer.tab = {match: getNotes(panel)};
        await w.submitCastApply(); answer.tab.apply = getNotes(status);
        w._selectedCast = 'series';
        await w.openCastApplyBulkMatch(); answer.tab.match_bulk = getNotes(panel);
        await submit.onclick(); answer.tab.apply_bulk = getNotes(panel);
    }
    if (input.offers) {
        const panel = list.parentElement.children[0];
        const getPanel = () => panel.children.map(note => [note.querySelectorAll('p').map(part => part.textContent), note.querySelectorAll('button').map(part => part.textContent)]);
        for (let i = 0; i < (input.redraws || 1); i++) { redraw(); }
        await settle(); await settle();
        answer.panel = getPanel();
        if (input.give) {
            const give = panel.querySelectorAll('button').find(part => part.textContent === input.give);
            give.click(); answer.disabled = give.disabled; await settle(); await settle();
            answer.after = getPanel();
        }
    }
    process.stdout.write(JSON.stringify({...answer, sent, toasts, errors, logs}));
})().catch(error => { console.error(error); process.exitCode = 1; });
