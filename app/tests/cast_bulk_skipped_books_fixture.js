// Drive the real bulk cast review with replies of the real server (#4227).
// stdin: {books, match, apply}. stdout: {review, body, result}, where `body` is what the page sends to apply_bulk.
const assert = require('node:assert/strict');
const fs = require('node:fs');
const vm = require('node:vm');

const source = fs.readFileSync(process.argv[2], 'utf8');
const {books, match, apply} = JSON.parse(fs.readFileSync(0, 'utf8'));
const handlers = source.slice(source.indexOf('// --- Series Cast:'), source.indexOf('// Identity anchors that take over'));
assert.ok(handlers.length > 1000);

let button = null;
const posts = [];
const panel = {
    html: '',
    get innerHTML() { return this.html; },
    set innerHTML(html) {
        this.html = html;
        button = html.includes('id="btn-cast-apply-bulk-submit"') ? {disabled: false} : null;
    },
    querySelector() { return this.html.includes('data-cast-bulk-match') ? this : null; },
};
const elements = {'cast-panel': panel, 'cast-status': {innerHTML: ''}, 'series-cast-card': {open: true}, 'cast-select': {value: 'series'}};
const ui = {
    console, clearVoiceSuggestions() {}, currentBookFilename: 'Current', _voiceSaveSnapshot: {book_token: 'token'},
    MutationObserver: class { observe() {} takeRecords() { return []; } },
    CSS: {escape: String},
    escapeHtml: text => String(text).replaceAll('&', '&amp;').replaceAll('<', '&lt;').replaceAll('"', '&quot;'),
    t: (key, text, values = {}) => text.replace(/\{(\w+)\}/g, (_, name) => values[name]),
    getActionErrorMessage: (title, error) => { throw error; },
    describeApiError: error => error.message,
    document: {
        getElementById: id => id === 'btn-cast-apply-bulk-submit' ? button : elements[id],
        querySelectorAll: selector => selector === '.cast-bulk-check:checked'
            ? books.map(name => ({dataset: {name}}))
            : Array.from(panel.html.matchAll(/data-char="([^"]+)" checked/g), row => ({dataset: {char: row[1]}})),
        querySelector: () => ({value: panel.html.match(/value="([^"]+)" selected/)[1]}),
    },
    API: {post: async (path, body) => {
        posts.push([path, JSON.parse(JSON.stringify(body))]);
        return path === '/api/voice_library/match_bulk' ? match : apply;
    }},
};
ui.window = ui;
ui._selectedCast = 'series';
vm.runInContext(handlers, vm.createContext(ui));
ui._voiceLibrary.casts = [{name: 'series', members: [{name: 'Anna', key: 'anna'}]}];

(async () => {
    await ui.openCastApplyBulkMatch();
    const review = panel.html;
    await button.onclick();
    assert.deepEqual(posts.map(([path]) => path), ['/api/voice_library/match_bulk', '/api/voice_library/apply_bulk']);
    process.stdout.write(JSON.stringify({review, body: posts[1][1], result: panel.html}));
})().catch(error => { console.error(error); process.exitCode = 1; });
