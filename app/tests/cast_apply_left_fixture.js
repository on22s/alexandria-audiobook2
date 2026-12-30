// A save of a cast to the open book that ends after the user left its review (#4656).
const assert = require('node:assert/strict');
const {test} = require('node:test');
const {setup, settle} = require('./cast_panel_page.cjs');

const savedLater = {message: 'Applied 1 voice — cast "CastA"', type: 'success', lasting: false};
const failedLater = {type: 'error', lasting: true, message: 'Applying cast voices failed — cast "CastA". '
    + 'Reload Voices and review the current book assignments before applying again. Details: offline'};
const reloadFailed = {type: 'warning', lasting: true, message: 'Voice reload failed. Check the current book and saved voices '
    + 'before retrying. Review any unsaved edits shown in Voices. Details: cards unavailable'};

async function startSave() {
    const f = setup();
    await settle(f.matchOpenBook(), 'FirstHero');
    const done = f.submit(), request = f.requests.at(-1);
    assert.equal(request.path, '/api/voice_library/apply');
    return {f, done, request};
}

function end(request, outcome, reply = {count: 1}) {
    if (outcome === 'success') { request.resolve(reply); } else { request.reject(Error('offline')); }
}

// The page calls the reload some steps after the reply. A page that never calls it must fail here, not hang.
async function waitForReload(getReload) {
    for (let step = 0; step < 50 && !getReload(); step++) { await Promise.resolve(); }
    assert.ok(getReload(), 'the voice cards must reload');
}

const LEAVE = [
    f => f.ui.renderCastMembers(),
    f => f.ui.openCastApplyBulk(),
    f => f.ui.openCastSave(),
    f => settle(f.matchOpenBook(), 'SecondHero'),
    f => { f.matchOpenBook(); },
    f => settle(f.match('Saved'), 'SavedHero'),
    f => { f.match('Saved'); },
    f => { f.change('CastB'); },
    f => { f.change('CastB'); f.change('CastA'); },
    f => { f.ui._selectedCast = 'CastB'; },
    f => { f.card.open = false; },
    f => { f.card.open = false; f.card.open = true; },
];

for (const outcome of ['success', 'failure']) {
    test(`a save that ends in ${outcome} is told once in a toast, whatever the user opened meanwhile`, async () => {
        for (const leave of LEAVE) {
            const {f, done, request} = await startSave();
            // The app redraws the cast panel in loadVoices(), so that would remove the newer view.
            f.ui.loadVoices = async () => f.ui.renderCastMembers();
            await leave(f);
            await Promise.resolve();
            const [panel, status] = f.snapshot();
            assert.deepEqual(f.toasts, [], String(leave));
            end(request, outcome);
            await done;
            assert.deepEqual(f.toasts, [outcome === 'success' ? savedLater : failedLater], String(leave));
            assert.deepEqual(f.snapshot().slice(0, 2), [panel, status], String(leave));
            assert.deepEqual(f.reloads, outcome === 'success' ? ['cards'] : [], String(leave));
        }
    });

    test(`a save that ends in ${outcome} on its own page needs no toast`, async () => {
        const {f, done, request} = await startSave();
        end(request, outcome);
        await done;
        assert.match(f.snapshot()[1], outcome === 'success' ? /Applied 1 voice/ : /Applying cast voices failed\. .*offline/);
        assert.deepEqual(f.toasts, []);
        assert.deepEqual(f.reloads, outcome === 'success' ? ['all'] : []);
    });

    test(`a reply of ${outcome} in the same turn as a close is told once`, async () => {
        const {f, done, request} = await startSave();
        end(request, outcome);
        f.card.open = false;
        f.card.open = true;
        await done;
        const told = [...f.toasts.map(toast => toast.message), f.snapshot()[1]].filter(Boolean);
        assert.equal(told.length, 1);
        assert.match(told[0], outcome === 'success' ? /Applied 1 voice/ : /Applying cast voices failed.*offline/);
    });

    test(`a save that ends in ${outcome} after another book opened names its own book`, async () => {
        const {f, done, request} = await startSave();
        f.ui.currentBookFilename = 'Other';
        f.ui._voiceSaveSnapshot = {book_token: 'other'};
        end(request, outcome);
        await done;
        const expected = outcome === 'success' ? savedLater : failedLater;
        assert.deepEqual(f.toasts, [{...expected, message: 'Current: ' + expected.message}]);
        assert.equal(f.snapshot()[1], '');
        assert.deepEqual(f.reloads, [], 'the other book loads its own voice cards');
    });
}

test('the toast has no book name if the page did not know it', async () => {
    const f = setup();
    f.ui.currentBookFilename = '';
    await settle(f.matchOpenBook(), 'Hero');
    const done = f.submit();
    f.ui.currentBookFilename = 'Other';
    f.requests[1].resolve({count: 1});
    await done;
    assert.deepEqual(f.toasts, [savedLater]);
});

test('the toast counts the voices and keeps the notes on the page', async () => {
    for (const [reply, toast] of [
        [{count: 2, warnings: []}, {message: 'Applied 2 voices — cast "CastA"', type: 'success', lasting: false}],
        [{count: 2, warnings: ['Label not saved', 'Age voice kept']},
            {message: 'Applied 2 voices — cast "CastA"\nLabel not saved\nAge voice kept', type: 'warning', lasting: true}],
        [{count: 0, warnings: []}, {message: 'Applied 0 voices — cast "CastA"', type: 'warning', lasting: true}],
    ]) {
        const {f, done, request} = await startSave();
        f.ui.renderCastMembers();
        end(request, 'success', reply);
        await done;
        assert.deepEqual(f.toasts, [toast]);
    }
});

test('a failed reload of the cards does not say that the save failed', async () => {
    for (const leave of [f => f.ui.renderCastMembers(), f => { f.change('CastB'); }]) {
        const {f, done, request} = await startSave();
        f.ui.refreshVoiceMetadata = async () => { throw Error('cards unavailable'); };
        leave(f);
        end(request, 'success');
        await done;
        assert.deepEqual(f.toasts, [savedLater, reloadFailed]);
        assert.equal(f.snapshot()[1], '');
        await settle(f.matchOpenBook(), 'NextHero');
        assert.deepEqual(f.apply(), {disabled: false, note: ''}, 'the lock is free again');
    }
});

test('a failed reload is told if the user left after the page showed the result', async () => {
    const {f, done, request} = await startSave();
    let fail;
    f.ui.loadVoices = () => new Promise((resolve, reject) => { fail = () => reject(Error('cards unavailable')); });
    end(request, 'success');
    await waitForReload(() => fail);
    assert.match(f.snapshot()[1], /Applied 1 voice/);
    f.change('CastB');
    fail();
    await done;
    assert.deepEqual(f.toasts, [reloadFailed]);
});

test('a failed reload stays on the status line if the reload itself redrew the panel', async () => {
    const {f, done, request} = await startSave();
    // The app redraws the member list before the voice cards, so the review can be gone although the user stayed.
    f.ui.loadVoices = async () => { f.ui.renderCastMembers(); throw Error('cards unavailable'); };
    end(request, 'success');
    await done;
    assert.match(f.snapshot()[1], /cards unavailable/);
    assert.deepEqual(f.toasts, []);
});

test('a failed reload of a book that is no longer open is not told', async () => {
    const {f, done, request} = await startSave();
    let fail;
    f.ui.refreshVoiceMetadata = () => new Promise((resolve, reject) => { fail = () => reject(Error('cards unavailable')); });
    f.ui.renderCastMembers();
    end(request, 'success');
    await waitForReload(() => fail);
    f.ui.currentBookFilename = 'Other';
    fail();
    await done;
    assert.deepEqual(f.toasts, [savedLater]);
});

test('a new review waits until the cards show the save that the user left', async () => {
    const {f, done, request} = await startSave();
    let finish;
    f.ui.refreshVoiceMetadata = () => new Promise(resolve => { finish = resolve; });
    f.change('CastB');
    end(request, 'success');
    await waitForReload(() => finish);
    await settle(f.matchOpenBook(), 'NextHero');
    assert.deepEqual(f.apply(), {disabled: true, note: 'Apply cast is still running.'});
    finish();
    await done;
    assert.deepEqual(f.apply(), {disabled: false, note: ''});
});

test('collapsing keeps a review that is not saving', async () => {
    const f = setup();
    async function collapse() {
        f.card.open = false;
        f.card.open = true;
        await Promise.resolve();
    }
    await settle(f.matchOpenBook(), 'FirstHero');
    const idle = f.snapshot();
    await collapse();
    assert.deepEqual(f.snapshot(), idle);
    const done = f.submit();
    await settle(f.matchOpenBook(), 'SecondHero');
    const waiting = f.snapshot();
    await collapse();
    assert.deepEqual(f.snapshot(), waiting, 'a review that waits for an earlier save stays too');
    f.ui.openCastSave();
    const form = f.snapshot();
    await collapse();
    assert.deepEqual(f.snapshot(), form);
    f.requests[1].resolve({count: 1});
    await done;
    assert.deepEqual(f.toasts, [savedLater]);
});

test('collapsing keeps a form that replaced the review of a running save', async () => {
    const {f, done, request} = await startSave();
    f.ui.openCastSave();
    const form = f.snapshot();
    f.card.open = false;
    f.card.open = true;
    await Promise.resolve();
    assert.deepEqual(f.snapshot(), form);
    end(request, 'success');
    await done;
    assert.deepEqual(f.toasts, [savedLater]);
});
