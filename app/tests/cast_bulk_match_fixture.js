// Drive the Series Cast handlers with manually ordered match and apply replies.
const assert = require('node:assert/strict');
const fs = require('node:fs');
const {test} = require('node:test');
const vm = require('node:vm');

const source = fs.readFileSync(process.argv[2], 'utf8');
const handlers = source.slice(source.indexOf('// --- Series Cast:'), source.indexOf('// Identity anchors that take over'));

function setup() {
    const requests = [];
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
        set innerHTML(html) {
            this.html = html;
            button = html.includes('id="btn-cast-apply-bulk-submit"') ? {disabled: false} : null;
            const wait = html.match(/id="cast-bulk-apply-wait"([^>]*)>([^<]*)</);
            note = wait ? {hidden: /\bhidden\b/.test(wait[1]), text: wait[2]} : null;
        },
        get innerHTML() { return this.html; },
        querySelector(selector) {
            assert.equal(selector, '[data-cast-bulk-match]');
            return this.html.includes('data-cast-bulk-match') ? this : null;
        },
    };
    const elements = {'cast-panel': panel, 'cast-select': select, 'cast-status': status, 'series-cast-card': card};
    const document = {
        getElementById: id => ({'btn-cast-apply-bulk-submit': button, 'cast-bulk-apply-wait': note})[id] ?? elements[id],
        querySelectorAll(selector) {
            if (selector === '.cast-bulk-check:checked') { return [{dataset: {name: book}}]; }
            assert.equal(selector, '.cast-apply-check:checked');
            const row = panel.innerHTML.match(/data-char="([^"]+)" checked/);
            return row ? [{dataset: {char: row[1]}}] : [];
        },
        querySelector(selector) {
            assert.ok(panel.innerHTML.includes(selector.match(/data-char="[^"]+"/)[0]));
            return {value: panel.innerHTML.match(/value="([^"]+)" selected/)[1]};
        },
    };
    const ui = {
        document, MutationObserver, CSS: {escape: String}, escapeHtml: String, clearVoiceSuggestions() {},
        currentBookFilename: 'Current', _voiceSaveSnapshot: {book_token: 'token'},
        t: (key, text, values) => text.replace(/\{(\w+)\}/g, (_, name) => values[name]),
        getActionErrorMessage: (title, error) => title + error.message,
        API: {post: (path, body) => new RequestPromise((resolve, reject) => {
            requests.push({path, body: JSON.parse(JSON.stringify(body)), resolve, reject});
        })},
    };
    ui.window = ui;
    ui._selectedCast = select.value;
    // A host Promise adds a cross-realm await step and lets the observer
    // run first even when the API reply was queued before the close.
    const RequestPromise = vm.runInContext('Promise', vm.createContext(ui));
    vm.runInContext(handlers, ui);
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
    function snapshot() { return [panel.innerHTML, status.innerHTML, button]; }
    return {ui, card, elements, change, match, requests, snapshot, submit: () => button.onclick(),
        apply: () => ({disabled: button.disabled, note: note.hidden ? '' : note.text})};
}

const READY = {disabled: false, note: ''};
const WAITING = {disabled: true, note: 'Apply to multiple books is still running.'};

async function settle(request, character) {
    if (character) {
        request.resolve({book_count: 1, book_tokens: {[request.body.script_names[0]]: 'reviewed'}, proposals: [{character, line_count: 2,
            match: {key: request.body.name + 'Voice', exact: true}}]});
    } else {
        request.reject(Error('match failed'));
    }
    await request.done;
}

for (const stale of ['OldHero', null]) {
    const outcome = stale ? 'success' : 'error';
    for (const cast of ['CastA', 'CastB']) {
        test(`late match ${outcome} cannot replace the newer ${cast} review`, async () => {
            const f = setup();
            const old = f.match('First');
            if (cast === 'CastB') { f.change(cast); }
            await settle(f.match('Second'), 'NewHero');
            const review = f.snapshot();
            await settle(old, stale);
            assert.deepEqual(f.snapshot(), review);
            assert.match(review[0], /NewHero/);
            const done = f.submit();
            const apply = f.requests[2];
            assert.equal(apply.path, '/api/voice_library/apply_bulk');
            assert.deepEqual(apply.body, {cast, script_names: ['Second'], mapping: {NewHero: cast + 'Voice'}, book_tokens: {Second: 'reviewed'}});
            apply.resolve({results: [{name: 'Second', count: 1}]});
            await done;
            assert.match(f.snapshot()[0], /Applied to 1 book/);
        });
    }

    test(`dismissed and replaced panels ignore a late match ${outcome}`, async () => {
        for (const replace of [
            f => f.ui.renderCastMembers(),
            f => f.ui.openCastApplyBulk(),
            f => f.ui.openCastSave(),
            f => { f.change('CastB'); f.change('CastA'); },
            f => { f.ui._selectedCast = 'CastB'; },
            f => { f.card.open = false; },
            f => { f.ui.document.getElementById = () => null; },
            f => { f.elements['cast-panel'] = {innerHTML: ''}; },
            f => { f.card.open = false; f.card.open = true; },
        ]) {
            const f = setup();
            const old = f.match('First');
            await replace(f);
            const before = f.snapshot();
            await settle(old, stale);
            assert.deepEqual(f.snapshot(), before, String(replace));
        }
    });

    test(`late apply ${outcome} leaves the new cast alone and releases the lock`, async () => {
        const f = setup();
        await settle(f.match('First'), 'FirstHero');
        const done = f.submit();
        const duplicate = f.submit();
        assert.equal(f.requests.length, 2);
        await duplicate;
        assert.equal(f.snapshot()[2].disabled, true);
        f.change('CastB');
        await settle(f.match('Second'), 'SecondHero');
        const review = f.snapshot();
        if (stale) { f.requests[1].resolve({results: [{name: 'First', count: 1}]}); }
        else { f.requests[1].reject(Error('old apply failed')); }
        await done;
        assert.deepEqual(f.snapshot(), review);
        const retry = f.submit();
        assert.equal(f.requests[3].body.cast, 'CastB');
        f.requests[3].resolve({results: [{name: 'Second', count: 1}]});
        await retry;
    });
}

for (const outcome of ['success', 'failure']) {
    test(`a review opened during an earlier save says Apply is waiting until that save ends in ${outcome} (#4226)`, async () => {
        const f = setup();
        await settle(f.match('First'), 'FirstHero');
        assert.deepEqual(f.apply(), READY);
        const first = f.submit();
        assert.deepEqual(f.apply(), {disabled: true, note: ''}, 'the running save needs no note about itself');
        f.change('CastB');
        await settle(f.match('Second'), 'SecondHero');
        assert.deepEqual(f.apply(), WAITING);
        await settle(f.match('Third'), 'ThirdHero');
        assert.deepEqual(f.apply(), WAITING, 'a second new review still waits');
        await f.submit();
        assert.equal(f.requests.length, 4, 'the lock still allows one save');
        if (outcome === 'success') { f.requests[1].resolve({results: [{name: 'First', count: 1}]}); }
        else { f.requests[1].reject(Error('first save failed')); }
        await first;
        assert.deepEqual(f.apply(), READY);
        const second = f.submit();
        assert.deepEqual(f.requests[4].body, {cast: 'CastB', script_names: ['Third'], mapping: {ThirdHero: 'CastBVoice'}, book_tokens: {Third: 'reviewed'}});
        f.requests[4].resolve({results: [{name: 'Third', count: 1}]});
        await second;
        assert.match(f.snapshot()[0], /Applied to 1 book/);
    });
}

test('a match that ends after the earlier save opens a ready review (#4226)', async () => {
    const f = setup();
    await settle(f.match('First'), 'FirstHero');
    const first = f.submit();
    const second = f.match('Second');
    f.requests[1].resolve({results: [{name: 'First', count: 1}]});
    await first;
    await settle(second, 'SecondHero');
    assert.deepEqual(f.apply(), READY);
});

test('a failed save leaves its own review ready to retry (#4226)', async () => {
    const f = setup();
    await settle(f.match('First'), 'Hero');
    const failed = f.submit();
    f.requests[1].reject(Error('offline'));
    await failed;
    assert.match(f.snapshot()[1], /offline/);
    assert.deepEqual(f.apply(), READY);
    const retry = f.submit();
    f.requests[2].resolve({results: [{name: 'First', count: 1}]});
    await retry;
    assert.match(f.snapshot()[0], /Applied to 1 book/);
});

test('collapsing keeps a review that waits for an earlier save (#4226)', async () => {
    const f = setup();
    await settle(f.match('First'), 'FirstHero');
    const first = f.submit();
    await settle(f.match('Second'), 'SecondHero');
    const review = f.snapshot();
    f.card.open = false;
    f.card.open = true;
    await Promise.resolve();
    assert.deepEqual(f.snapshot(), review);
    assert.deepEqual(f.apply(), WAITING);
    f.requests[1].resolve({results: [{name: 'First', count: 1}]});
    await first;
    assert.deepEqual(f.apply(), READY);
});

test('a detached Apply button cannot submit rows from a newer review', async () => {
    const f = setup();
    await settle(f.match('First'), 'FirstHero');
    const old = f.snapshot()[2];
    await settle(f.match('Second'), 'SecondHero');
    const stale = old.onclick();
    assert.equal(f.requests.length, 2);
    await stale;
});

test('Apply uses the reviewed cast even if selection changes while collecting the mapping', async () => {
    const f = setup();
    await settle(f.match('First'), 'Hero');
    const collect = f.ui._collectCastApplyMapping;
    f.ui._collectCastApplyMapping = () => {
        f.ui._selectedCast = 'CastB';
        return collect();
    };
    const done = f.submit();
    assert.deepEqual(f.requests[1].body, {cast: 'CastA', script_names: ['First'], mapping: {Hero: 'CastAVoice'}, book_tokens: {First: 'reviewed'}});
    f.requests[1].resolve({results: [{name: 'First', count: 1}]});
    await done;
    assert.equal(f.snapshot()[1], '');
});

test('a current failure reports the error and returns to cast members', async () => {
    const f = setup();
    await settle(f.match('First'), null);
    assert.match(f.snapshot()[1], /match failed/);
    assert.match(f.snapshot()[0], /Cast members/);
});

test('single and bulk matching cannot replace each other after a panel change', async () => {
    const f = setup();
    const single = f.ui.openCastApply();
    await f.ui.openCastApplyBulk();
    const bulk = f.match('First');
    const pending = f.snapshot();
    f.requests[0].resolve({proposals: [{character: 'Old'}]});
    await single;
    assert.deepEqual(f.snapshot(), pending);
    const latest = f.ui.openCastApply();
    const current = f.snapshot();
    await settle(bulk, 'Late');
    assert.deepEqual(f.snapshot(), current);
    f.requests[2].resolve({proposals: [{character: 'CurrentHero'}]});
    await latest;
    assert.match(f.snapshot()[0], /CurrentHero/);
});

test('deleting the selected cast invalidates the match before the library refresh', async () => {
    const f = setup();
    const match = f.match('First');
    f.ui.applyConfirmedVoiceRemoval = (button, message, remove) => remove();
    f.ui.formatUiSafetyText = f.ui.t;
    f.ui.API.del = async () => {};
    let refresh;
    const refreshing = new Promise(resolve => {
        f.ui.loadCastLibrary = () => new Promise(done => { refresh = done; resolve(); });
    });
    const deletion = f.ui.deleteCast();
    await refreshing;
    assert.equal(f.ui._selectedCast, '');
    const before = f.snapshot();
    await settle(match, 'DeletedHero');
    const empty = f.ui.openCastApplyBulkMatch();
    assert.equal(f.requests.length, 1);
    await empty;
    assert.deepEqual(f.snapshot(), before);
    refresh();
    await deletion;
});

test('collapsing preserves an idle review but dismisses an in-flight apply', async () => {
    const f = setup();
    await settle(f.match('First'), 'Hero');
    const review = f.snapshot();
    async function collapse() {
        f.card.open = false;
        f.card.open = true;
        await Promise.resolve();
    }
    await collapse();
    assert.deepEqual(f.snapshot(), review);
    const done = f.submit();
    await collapse();
    const closed = f.snapshot();
    assert.match(closed[0], /Cast members/);
    f.requests[1].resolve({results: [{name: 'First', count: 1}]});
    await done;
    assert.deepEqual(f.snapshot(), closed);
});

for (const outcome of ['success', 'failure']) {
    test(`match ${outcome} queued before close cannot render after an immediate reopen`, async () => {
        const f = setup();
        const request = f.match('Before close');
        const done = settle(request, outcome === 'success' ? 'Dismissed' : null);
        f.card.open = false;
        f.card.open = true;
        await done;
        const [panel, status, button] = f.snapshot();
        assert.match(panel, /Cast members/);
        assert.equal(status, '');
        assert.equal(button, null);
    });

    test(`apply ${outcome} queued before close cannot render after an immediate reopen`, async () => {
        const f = setup();
        await settle(f.match('Before close'), 'Hero');
        const done = f.submit();
        if (outcome === 'success') { f.requests[1].resolve({results: [{name: 'Before close', count: 1}]}); }
        else { f.requests[1].reject(Error('dismissed apply')); }
        f.card.open = false;
        f.card.open = true;
        await done;
        const [panel, status, button] = f.snapshot();
        assert.match(panel, /Cast members/);
        assert.equal(status, '');
        assert.equal(button, null);
    });
}

test('writing the open attribute again does not dismiss a pending match', async () => {
    const f = setup();
    const current = f.match('First');
    f.card.open = true;
    f.card.open = true;
    await settle(current, 'Kept');
    assert.match(f.snapshot()[0], /Kept/);
});

test('a close queued before a new match does not dismiss the new match', async () => {
    const f = setup();
    const old = f.match('Before close');
    f.card.open = false;
    f.card.open = true;
    const current = f.match('After close');
    await Promise.resolve();
    f.card.dispatchEvent(Object.assign(new Event('toggle'), {oldState: 'open', newState: 'open'}));
    await settle(old, 'Dismissed');
    await settle(current, 'Kept');
    assert.match(f.snapshot()[0], /Kept/);
});

test('a closed idle review cannot submit until it reopens', async () => {
    const f = setup();
    await settle(f.match('First'), 'Hero');
    f.card.open = false;
    const hidden = f.submit();
    assert.equal(f.requests.length, 1);
    await hidden;
    f.card.open = true;
    const done = f.submit();
    assert.equal(f.requests.length, 2);
    f.requests[1].resolve({results: [{name: 'First', count: 1}]});
    await done;
    assert.match(f.snapshot()[0], /Applied to 1 book/);
});

test('a close delivered on its own dismisses the pending match before reopening', async () => {
    const f = setup();
    const old = f.match('First');
    f.card.open = false;
    await Promise.resolve();
    const closed = f.snapshot();
    assert.match(closed[0], /Cast members/);
    f.card.open = true;
    await settle(old, 'Dismissed');
    assert.deepEqual(f.snapshot(), closed);
});
