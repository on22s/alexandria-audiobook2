'use strict';
const assert = require('node:assert/strict');
const vm = require('node:vm');
const {runCoreScripts} = require('./frontend_source.cjs');
const tick = () => new Promise(resolve => setImmediate(resolve));
function deferred() {
    let resolve, reject;
    const promise = new Promise((yes, no) => { resolve = yes; reject = no; });
    return {promise, resolve, reject};
}
const fields = new Map();
function field(id) {
    if (!fields.has(id)) {
        fields.set(id, {
            disabled: false, value: '', style: {}, dataset: {},
            classList: {add() {}, remove() {}, toggle() {}, contains: () => false},
            addEventListener() {}, getAttribute: () => null, setAttribute() {}, removeAttribute() {},
            querySelectorAll: () => []
        });
    }
    return fields.get(id);
}

const document = {
    documentElement: field('html'), body: field('body'), addEventListener() {},
    getElementById: field, querySelectorAll: () => [], querySelector: field,
    createElement: () => ({style: {}})
};
const page = runCoreScripts(undefined, {
    document, addEventListener() {}, MutationObserver: class { observe() {} },
    t: (_, english) => english, formatUiSafetyText: (_, english) => english,
    CSS: {escape: String}, URLSearchParams,
    localStorage: {getItem: () => null}, fetch: () => new Promise(() => {})
});
const run = code => vm.runInContext(code, page);
run(`
    currentBookFilename = chunkSnapshotBook = 'book';
    chunkSnapshotBookToken = 'token';
    cachedChunks = [{id: 1, uid: 'abc'}, {id: 2, uid: 'def'}];
    _voiceSaveSnapshot = {book_token: 'token'};
`);
const posts = [], errors = [], polls = [];
const checked = [{dataset: {name: 'A', char: 'A'}}];
const alias = {querySelector: s => ({value: s === '.nick-alias' ? 'Al' : 'Alice'})};
const rows = [1, 2].map(id => {
    const button = field('generate' + id);
    const row = {
        action: button,
        dataset: {uid: id === 1 ? 'abc' : 'def', bookToken: 'token'}, querySelectorAll: () => [],
        querySelector: s => s === '.chunk-text' ? field('text' + id)
            : s === '.chunk-actions button:not([data-src])' && row.action === button ? button : null
    };
    button.replaceWith = progress => {
        row.action = progress;
        progress.replaceWith = node => { row.action = node; };
    };
    return row;
});
field('text1').value = field('text2').value = 'Line';
field('review-batch-mode').checked = true;
const cards = ['A', 'B'].map(name => {
    field(name).dataset.voice = name;
    return field(name);
});
document.querySelectorAll = sel => {
    if (sel === '.voice-suggestion button[data-voice]') { return cards; }
    if (sel.endsWith(':checked')) { return checked; }
    if (sel === '#nick-alias-rows .nick-alias-row') { return [alias]; }
    return [];
};
document.querySelector = sel => {
    if (sel.startsWith('.cast-apply-target')) { return {value: 'role'}; }
    if (sel.startsWith('tr[data-id=')) { return rows[Number(sel.match(/\d+/)[0]) - 1]; }
    return null;
};
Object.assign(page, {
    _selectedCast: 'Cast',
    _voiceSuggestions: {A: {type: 'lora'}, B: {type: 'lora'}},
    loadVoices() {}, loadCastLibrary() {}, loadChunks() {}, showToast() {},
    setCastStatus(text, failed) { if (failed) { errors.push(text); } },
    showActionError(_, error) { errors.push(error); }, getActionErrorMessage: (_, error) => error,
    confirmIfRemote: async () => true, _resetPauseBtn() {}, refreshReviewRestart() { page.syncReviewRestartButtons(); },
    applyReviewContextWindow: () => 0, scheduleGenerationChunkPoll() {},
    _startPolling: (_, __, poll) => polls.push(poll), createTaskLogRenderer: () => () => {},
    _showTaskRecoveryPanel() {}, notifyJobDone() {}, escapeHtml: String
});
run('API').post = (url, body) => {
    const gate = deferred();
    posts.push({url, body, ...gate});
    return gate.promise;
};
const generateUrl = '/api/chunks/1/generate?expected_book_token=token&expected_uid=abc';
const handlers = [
    ['submitCastSave', [], '/api/voice_library/save', 'btn-cast-save-submit'],
    ['submitCastApply', [], '/api/voice_library/apply', 'btn-cast-apply-submit'],
    ['saveCharacterAliases', [], '/api/character_aliases', 'btn-save-character-aliases'],
    ['applyVoiceSuggestion', ['A'], '/api/suggest_voices/apply', 'A'],
    ['applyAllVoiceSuggestions', [], '/api/suggest_voices/apply_bulk', 'btn-apply-all-suggestions'],
    ['startBatchReview', [], '/api/review_script/batch/start', 'btn-review-batch-start'],
    ['generateChunk', [1], generateUrl, 'generate1']
];
const reply = {saved: {cast: ['A'], shared: []}, count: 1};

async function checkRenderedButton(name, id) {
    // field() creates missing elements. Check the real panels before using that stand-in.
    let panel = 'cast-panel';
    if (name === 'submitCastSave') {
        page._voiceLibrary.current_characters = [{name: 'A', line_count: 30}];
        page.openCastSave();
    } else if (name === 'submitCastApply') {
        page._voiceLibrary.shared = [{key: 'role', name: 'A'}];
        const openApply = page.openCastApply();
        assert.deepEqual(posts.map(p => p.url), ['/api/voice_library/match']);
        posts.shift().resolve({book_token: 'match', proposals: [{character: 'A', match: {key: 'role', exact: true}}]});
        await openApply;
    } else if (name === 'saveCharacterAliases') {
        panel = 'nickname-aliases-panel';
        const api = run('API');
        const savedGet = api.get;
        api.get = async () => ({Al: 'Alice'});
        await page.loadCharacterAliases(true);
        api.get = savedGet;
    } else {
        return;
    }
    const buttons = field(panel).innerHTML.match(/<button\b[^>]*>/g) || [];
    const submit = buttons.find(tag => tag.includes(` onclick="${name}()"`));
    assert.equal(submit?.match(/\sid="([^"]+)"/)?.[1], id, name + ' must have its own button ID');
}

async function doubleClicks() {
    for (const [name, args, url, id] of handlers) {
        await checkRenderedButton(name, id);
        const button = field(id);
        const click = () => page[name](...args);
        if (!['applyVoiceSuggestion', 'applyAllVoiceSuggestions'].includes(name)) {
            button.disabled = true;
            const held = click();
            await tick();
            assert.deepEqual(posts.map(p => p.url), [url], name);
            posts.shift().reject(new Error('refused'));
            await held;
            if (name === 'startBatchReview') {
                assert.match(field('review-batch-status-msg').innerHTML, /refused/);
            } else {
                assert.match(String(errors.shift()), /refused/);
            }
            assert.equal(button.disabled, true, name + ' must leave an already disabled button disabled');
            button.disabled = false;
            if (name === 'startBatchReview') { page.syncReviewRestartButtons(); }
        }
        for (const refuse of [false, true, false]) {
            const first = click();
            const disabled = button.disabled;
            const second = click();
            await tick();
            assert.deepEqual(posts.map(p => p.url), [url], name);
            assert.equal(disabled, true, name + ' must disable before yielding');
            const third = click();
            await tick();
            assert.equal(posts.length, 1, name + ' must stay busy through the POST');
            const post = posts.shift();
            if (refuse) { post.reject(new Error('refused')); }
            else { post.resolve(reply); }
            await Promise.all([first, second, third]);
            if (name === 'startBatchReview') {
                assert.equal(field('btn-review-batch-fresh').disabled, !refuse);
                if (refuse) {
                    assert.match(field('review-batch-status-msg').innerHTML, /refused/);
                } else {
                    assert.equal(button.disabled, true, 'the poller now owns the button');
                    polls.shift().onDone({tasks: [{name: 'A', status: 'done'}]});
                }
            } else if (refuse) {
                assert.match(String(errors.shift()), /refused/);
            }
            if (name === 'generateChunk') {
                if (refuse) { assert.equal(rows[0].action, button, 'retry before the redraw'); }
                else {
                    assert.notEqual(rows[0].action, button, 'generateChunk replaces the button');
                    assert.match(rows[0].action.className, /tp-indeterminate/);
                    rows[0].action = button; // Simulate the next poll rendering the row.
                }
            }
            assert.deepEqual(errors, [], name);
            assert.equal(button.disabled, false, name + ' must recover');
        }
    }
    // An accepted render may be running even when local polling fails to start.
    page.scheduleGenerationChunkPoll = () => { throw Error('poll failed'); };
    const accepted = page.generateChunk(1);
    await tick();
    assert.deepEqual(posts.map(p => p.url), [generateUrl]);
    posts.shift().resolve(reply);
    await accepted;
    assert.match(String(errors.shift()), /poll failed/);
    assert.notEqual(rows[0].action, field('generate1'), 'keep the accepted render busy until reload');
}

async function distinctItems() {
    const a = page.applyVoiceSuggestion('A');
    assert.equal(field('B').disabled, false);
    const b = page.applyVoiceSuggestion('B');
    const bulk = page.applyAllVoiceSuggestions();
    assert.deepEqual(posts.map(p => p.body.character), ['A', 'B']);
    posts.shift().resolve(reply);
    await a;
    assert.equal(field('B').disabled, true);
    assert.equal(field('btn-apply-all-suggestions').disabled, true);
    posts.shift().resolve(reply);
    await Promise.all([b, bulk]);
    field('A').disabled = true;
    const applyAll = page.applyAllVoiceSuggestions();
    const overlapping = page.applyVoiceSuggestion('B');
    assert.equal(field('B').disabled, true);
    assert.deepEqual(posts.map(p => p.url), ['/api/suggest_voices/apply_bulk']);
    posts.shift().resolve(reply);
    await Promise.all([applyAll, overlapping]);
    assert.equal(field('A').disabled, true, 'preserve other button owners');
    assert.equal(field('B').disabled, false);

    const save = deferred();
    const edits = [];
    page.saveRowEdits = id => { edits.push(id); return save.promise; };
    const one = page.generateChunk(1);
    const again = page.generateChunk(1);
    const two = page.generateChunk(2);
    assert.deepEqual(edits, [1, 2]);
    save.resolve();
    await tick();
    assert.deepEqual(posts.map(p => p.url), [generateUrl, '/api/chunks/2/generate?expected_book_token=token&expected_uid=def']);
    posts.shift().resolve(reply);
    await Promise.all([one, again]);
    assert.equal(field('generate2').disabled, true);
    posts.shift().resolve(reply);
    await two;
    assert.deepEqual(errors, []);
}

async function cancellations() {
    const restart = deferred();
    page.confirmReviewRestart = () => restart.promise;
    const first = page.startBatchReview(true);
    const second = page.startBatchReview();
    assert.equal(field('btn-review-batch-fresh').disabled, true);
    restart.resolve(null);
    await Promise.all([first, second]);
    assert.equal(field('btn-review-batch-start').disabled, false);
    page.confirmIfRemote = async () => false;
    await page.startBatchReview();
    page.confirmIfRemote = async () => { throw Error('connection'); };
    await page.startBatchReview();
    assert.match(String(errors.shift()), /connection/);
    assert.equal(field('btn-review-batch-start').disabled, false);
    page.confirmIfRemote = async () => true;

    field('text1').value = ' ';
    await page.generateChunk(1);
    assert.equal(field('generate1').disabled, false);
    field('text1').value = 'Line';
    assert.equal(posts.length, 0);

    // Hold the real override prompt between the first POST and a possible retry.
    for (const [name, args] of [['applyVoiceSuggestion', ['A']], ['applyAllVoiceSuggestions', []]]) {
        const confirm = deferred();
        let prompts = 0;
        page.showConfirm = () => { prompts++; return confirm.promise; };
        const pending = page[name](...args);
        posts.shift().reject(Object.assign(Error('overrides'), {
            status: 409, detail: {code: 'voice_overrides', overrides: []}
        }));
        await tick();
        assert.deepEqual(errors, []);
        assert.equal(prompts, 1);
        const duplicate = page[name](...args);
        assert.equal(posts.length, 0, name);
        confirm.resolve(false);
        await Promise.all([pending, duplicate]);
    }
    assert.deepEqual(errors, []);
    await doubleClicks();
}

async function missingActions() {
    const selector = rows[0].querySelector;
    rows[0].querySelector = s => s === '.chunk-text' ? selector(s) : null;
    const attempt = page.generateChunk(1);
    await tick();
    assert.deepEqual(errors, []);
    assert.deepEqual(posts.map(p => p.url), [generateUrl]);
    posts.shift().resolve(reply);
    await attempt;
}

let done = false;
process.on('beforeExit', () => assert(done, 'unsettled handler'));
const scenario = {doubleClicks, distinctItems, cancellations, missingActions}[process.argv[2]];
scenario().then(() => { done = true; }, error => { console.error(error); process.exitCode = 1; done = true; });
