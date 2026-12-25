// Drive the Series Cast handlers with manually ordered match and apply replies.
const assert = require('node:assert/strict');
const fs = require('node:fs');
const {test} = require('node:test');
const vm = require('node:vm');

const source = fs.readFileSync(process.argv[2], 'utf8');
const handlers = source.slice(source.indexOf('// --- Series Cast:'), source.indexOf('// Identity anchors that take over'));

function setup() {
    const requests = [];
    const card = new EventTarget();
    card.open = true;
    const select = {value: 'CastA'};
    const status = {innerHTML: ''};
    let book, button;
    const panel = {
        set innerHTML(html) {
            this.html = html;
            button = html.includes('id="btn-cast-apply-bulk-submit"') ? {disabled: false} : null;
        },
        get innerHTML() { return this.html; },
        querySelector(selector) {
            assert.equal(selector, '[data-cast-bulk-match]');
            return this.html.includes('data-cast-bulk-match') ? this : null;
        },
    };
    const elements = {'cast-panel': panel, 'cast-select': select, 'cast-status': status, 'series-cast-card': card};
    const document = {
        getElementById: id => id === 'btn-cast-apply-bulk-submit' ? button : elements[id],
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
        document, CSS: {escape: String}, escapeHtml: String, clearVoiceSuggestions() {},
        currentBookFilename: 'Current', _voiceSaveSnapshot: {book_token: 'token'},
        t: (key, text, values) => text.replace(/\{(\w+)\}/g, (_, name) => values[name]),
        getActionErrorMessage: (title, error) => title + error.message,
        API: {post: (path, body) => new Promise((resolve, reject) => {
            requests.push({path, body: JSON.parse(JSON.stringify(body)), resolve, reject});
        })},
    };
    ui.window = ui;
    ui._selectedCast = select.value;
    vm.runInNewContext(handlers, ui);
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
    return {ui, card, elements, change, match, requests, snapshot, submit: () => button.onclick()};
}

async function settle(request, character) {
    if (character) {
        request.resolve({book_count: 1, proposals: [{character, line_count: 2,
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
            assert.deepEqual(apply.body, {cast, script_names: ['Second'], mapping: {NewHero: cast + 'Voice'}});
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
            f => { f.card.open = false; f.card.dispatchEvent(new Event('toggle')); f.card.open = true; },
            f => f.card.dispatchEvent(Object.assign(new Event('toggle'), {oldState: 'open', newState: 'open'})),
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
    assert.deepEqual(f.requests[1].body, {cast: 'CastA', script_names: ['First'], mapping: {Hero: 'CastAVoice'}});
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
    function collapse() {
        f.card.open = false;
        f.card.dispatchEvent(new Event('toggle'));
        f.card.open = true;
    }
    collapse();
    assert.deepEqual(f.snapshot(), review);
    const done = f.submit();
    collapse();
    const closed = f.snapshot();
    assert.match(closed[0], /Cast members/);
    f.requests[1].resolve({results: [{name: 'First', count: 1}]});
    await done;
    assert.deepEqual(f.snapshot(), closed);
});
