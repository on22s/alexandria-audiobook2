// A stand-in for the page around the real Series Cast handlers. The caller orders every server reply.
const assert = require('node:assert/strict');
const fs = require('node:fs');
const vm = require('node:vm');
const {extractSection} = require('./frontend_source.cjs');

const source = fs.readFileSync(process.argv[2], 'utf8');
const handlers = extractSection(source, '// --- Series Cast:', '// Identity anchors that take over');
const errorText = extractSection(source, 'function showActionError(', 'function setFieldFeedback(');
const voiceRemoval = extractSection(source, 'async function applyConfirmedVoiceRemoval(', 'window.deleteVoiceCandidate =');
const voiceSnapshot = extractSection(source, 'function applyVoiceSnapshot(', 'function restoreVoiceDesignInputs(');

function setup() {
    const requests = [], reads = [], toasts = [], reloads = [];
    let open = true;
    let observer;
    let records = [];
    class MutationObserver {
        constructor(callback) { this.callback = callback; }
        observe(target, options) {
            assert.equal(target, card);
            assert.deepEqual(Array.from(options.attributeFilter), ['open']);
            assert.equal(options.attributeOldValue, true);
            observer = this;
        }
        takeRecords() {
            const pending = records;
            records = [];
            return pending;
        }
    }
    class Disclosure extends EventTarget {
        get open() { return open; }
        set open(value) {
            if (observer && (open || value)) {
                if (!records.length) {
                    queueMicrotask(() => observer.callback(observer.takeRecords()));
                }
                records.push({oldValue: open ? '' : null});
            }
            open = value;
        }
    }
    const card = new Disclosure();
    const select = {value: 'CastA'};
    const status = {innerHTML: ''};
    let book, button, note;
    const panel = {
        html: '',
        firstElementChild: null,
        set innerHTML(html) {
            this.html = html;
            // Each drawing makes new elements, as on the real page. The elements of the drawing before it are gone.
            const view = {get isConnected() { return panel.firstElementChild === view; }};
            this.firstElementChild = html ? view : null;
            const submit = html.match(/<button\b[^>]*\bid="(btn-cast-apply(?:-bulk)?-submit)"[^>]*>/);
            const inline = submit?.[0].match(/\bonclick="([^"]+)"/)?.[1];
            button = submit ? {id: submit[1], disabled: false, onclick: inline && (() => vm.runInContext(inline, ui)),
                get isConnected() { return button === this; }} : null;
            const wait = html.match(/id="(cast-(?:bulk-)?apply-wait)"([^>]*)>([^<]*)</);
            note = wait ? {id: wait[1], hidden: /\bhidden\b/.test(wait[2]), text: wait[3]} : null;
        },
        get innerHTML() { return this.html; },
        querySelector(selector) {
            assert.equal(selector, '[data-cast-bulk-match]');
            return this.html.includes('data-cast-bulk-match') ? this : null;
        },
    };
    const elements = {'cast-panel': panel, 'cast-select': select, 'cast-status': status, 'series-cast-card': card,
        ...Object.fromEntries(['save', 'apply', 'apply-bulk', 'delete'].map(name => ['btn-cast-' + name, {disabled: false}]))};
    const document = {
        getElementById: id => [button, note].find(element => element?.id === id) ?? elements[id],
        querySelectorAll(selector) {
            if (selector === '.cast-bulk-check:checked') { return [{dataset: {name: book}}]; }
            assert.equal(selector, '.cast-apply-check:checked');
            const row = panel.innerHTML.match(/data-char="([^"]+)" checked/);
            return row ? [{dataset: {char: row[1]}}] : [];
        },
        querySelector(selector) {
            if (selector === '[data-cast-bulk-match]') { return panel.querySelector(selector); }
            if (selector === '.cast-apply-target') { return panel.innerHTML.includes('cast-apply-target') ? {} : null; }
            assert.ok(panel.innerHTML.includes(selector.match(/data-char="[^"]+"/)[0]));
            return {value: panel.innerHTML.match(/value="([^"]+)" selected/)[1]};
        },
    };
    const ui = {
        document, MutationObserver, CSS: {escape: String}, escapeHtml: String, clearVoiceSuggestions() {}, ensureVoiceRosterCache() {}, renderVoiceDrafts() {}, uiMessageMarkup: (key, text) => text,
        currentBookFilename: 'Current', _voiceSaveSnapshot: {book_token: 'token'},
        t: (key, text, values) => text.replace(/\{(\w+)\}/g, (_, name) => values[name]),
        showToast: (message, type = 'info', duration, lasting = type === 'error') => toasts.push({message, type, lasting}),
        // 'all' also redraws the cast panel in the app (loadVoices calls loadCastLibrary). 'cards' redraws only the voice cards.
        loadVoices: async () => { reloads.push('all'); },
        refreshVoiceMetadata: async () => { reloads.push('cards'); },
        API: {post: (path, body) => new RequestPromise((resolve, reject) => {
            requests.push({path, body: JSON.parse(JSON.stringify(body)), resolve, reject});
        }), del: path => new RequestPromise((resolve, reject) => { requests.push({path, resolve, reject}); }), get: path => new RequestPromise((resolve, reject) => { reads.push({path, resolve, reject}); })},
    };
    ui.window = ui;
    ui._selectedCast = select.value;
    // A host Promise adds a cross-realm await step and lets the observer
    // run first even when the API reply was queued before the close.
    const RequestPromise = vm.runInContext('Promise', vm.createContext(ui));
    ui.formatUiSafetyText = ui.t;
    ui.showConfirm = async () => true;
    vm.runInContext(errorText + handlers + voiceSnapshot + voiceRemoval, ui);
    ui._voiceLibrary.casts = ['CastA', 'CastB'].map(name => ({name, members: [{name, key: name + 'Voice'}]}));
    ui._loadScriptList = async () => {};
    function change(name) {
        select.value = name;
        ui.onCastChange();
    }
    function match(name) {
        book = name;
        const done = ui.openCastApplyBulkMatch();
        const request = requests.at(-1);
        assert.equal(request.path, '/api/voice_library/match_bulk');
        assert.deepEqual(request.body, {name: select.value, script_names: [name]});
        return {done, ...request};
    }
    function matchOpenBook() {
        const done = ui.openCastApply();
        const request = requests.at(-1);
        assert.equal(request.path, '/api/voice_library/match');
        assert.deepEqual(request.body, {name: select.value});
        return {done, ...request};
    }
    // The voices of the open book arrive, as after a load. The cards stay as they are.
    function publishVoices(token, revision = 'revision 1') {
        ui.applyVoiceSnapshot({voices: [], revision, book_token: token}, ui.currentBookFilename, {redraw: false, skipDefaultSave: true});
    }
    function snapshot() { return [panel.innerHTML, status.innerHTML, button]; }
    return {ui, card, elements, change, match, matchOpenBook, publishVoices, requests, reads, toasts, reloads, snapshot, submit: () => button.onclick(),
        apply: () => ({disabled: button.disabled, note: !note || note.hidden ? '' : note.text})};
}

async function settle(request, character) {
    if (character) {
        const books = request.body.script_names || [];
        request.resolve({book_count: 1, book_token: 'reviewed', book_tokens: Object.fromEntries(books.map(name => [name, 'reviewed'])), proposals: [{character, line_count: 2,
            match: {key: request.body.name + 'Voice', name: request.body.name, source: 'cast', exact: true}}]});
    } else {
        request.reject(Error('match failed'));
    }
    await request.done;
}

module.exports = {setup, settle};
