// Drive the Series Cast handlers with manually ordered match and apply replies.
const assert = require('node:assert/strict');
const {test} = require('node:test');
const {setup, settle} = require('./cast_panel_page.cjs');

const READY = {disabled: false, note: ''};
const WAITING = {disabled: true, note: 'Apply to multiple books is still running.'};

// The toast for a save of CastA to the book "First" whose review is no longer on the page (#4593).
const savedLater = [{message: 'Applied to 1 book — cast "CastA"', type: 'success', lasting: false}];
const failedLater = error => [{type: 'error', lasting: true, message: 'Applying cast to saved books failed — cast "CastA". '
    + 'Review the selected saved books and their voice assignments before applying again; some books may already have been updated. '
    + 'Details: ' + error}];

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
        assert.deepEqual(f.toasts, stale ? savedLater : failedLater('old apply failed'));
        const retry = f.submit();
        assert.equal(f.requests[3].body.cast, 'CastB');
        f.requests[3].resolve({results: [{name: 'Second', count: 1}]});
        await retry;
        assert.equal(f.toasts.length, 1, 'a result on the page needs no toast');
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

for (const outcome of ['success', 'failure']) {
    test(`a bulk save that ends in ${outcome} is told once, whatever the user opened meanwhile (#4593)`, async () => {
        for (const leave of [
            f => f.ui.renderCastMembers(),
            f => f.ui.openCastApplyBulk(),
            f => f.ui.openCastSave(),
            f => settle(f.match('Second'), 'SecondHero'),
            f => { f.match('Second'); },
            f => settle(f.matchOpenBook(), 'OpenHero'),
            f => { f.change('CastB'); },
            f => { f.change('CastB'); f.change('CastA'); },
            f => { f.card.open = false; },
        ]) {
            const f = setup();
            await settle(f.match('First'), 'FirstHero');
            const first = f.submit();
            await leave(f);
            await Promise.resolve();
            const [panel, status] = f.snapshot();
            assert.deepEqual(f.toasts, []);
            if (outcome === 'success') { f.requests[1].resolve({results: [{name: 'First', count: 1}]}); }
            else { f.requests[1].reject(Error('offline')); }
            await first;
            assert.deepEqual(f.toasts, outcome === 'success' ? savedLater : failedLater('offline'), String(leave));
            assert.deepEqual(f.snapshot().slice(0, 2), [panel, status], String(leave));
        }
    });
}

test('the toast for a bulk save names every book that failed or has a note (#4593)', async () => {
    const busy = {name: 'Busy', count: 0, error: 'English detail', message_key: 'error.voice.library_busy'};
    for (const [results, toast] of [
        [[{name: 'First', count: 2, warnings: []}, {name: 'Gone', count: 0, error: 'Saved script not found'}, busy],
            {message: 'Applied to 1 book; 2 failed — cast "CastA"\nGone: Saved script not found\nBusy: Translated detail', type: 'error', lasting: true}],
        [[{name: 'First', count: 2, warnings: ['Label not saved', 'Age voice kept']}, {name: 'Second', count: 1}],
            {message: 'Applied to 2 books — cast "CastA"\nFirst: Label not saved\nFirst: Age voice kept', type: 'warning', lasting: true}],
        [[], {message: 'No books updated — cast "CastA"', type: 'error', lasting: true}],
    ]) {
        const f = setup();
        f.ui.translateUiMessage = (key, english) => key === 'error.voice.library_busy' ? 'Translated detail' : english;
        await settle(f.match('First'), 'Hero');
        const done = f.submit();
        f.ui.renderCastMembers();
        f.requests[1].resolve({results});
        await done;
        assert.deepEqual(f.toasts, [toast]);
    }
});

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
    assert.deepEqual(f.toasts, [], 'the review on the page already shows the failure');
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
    assert.deepEqual(f.toasts, savedLater);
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
        assert.deepEqual(f.toasts, outcome === 'success' ? savedLater : failedLater('dismissed apply'));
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
