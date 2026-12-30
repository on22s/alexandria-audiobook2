// A single-book cast review that waits for an earlier single-book save (#4591).
const assert = require('node:assert/strict');
const {test} = require('node:test');
const {setup, settle} = require('./cast_panel_page.cjs');

const READY = {disabled: false, note: ''};
const WAITING = {disabled: true, note: 'Apply cast is still running.'};
const APPLY = '/api/voice_library/apply';

for (const outcome of ['success', 'failure']) {
    test(`a review opened during an earlier save says Apply is waiting until that save ends in ${outcome}`, async () => {
        const f = setup();
        await settle(f.matchOpenBook(), 'FirstHero');
        assert.deepEqual(f.apply(), READY);
        const first = f.submit();
        assert.equal(f.requests[1].path, APPLY);
        assert.deepEqual(f.apply(), {disabled: true, note: ''}, 'the running save needs no note about itself');
        f.change('CastB');
        await settle(f.matchOpenBook(), 'SecondHero');
        assert.deepEqual(f.apply(), WAITING);
        await settle(f.matchOpenBook(), 'ThirdHero');
        assert.deepEqual(f.apply(), WAITING, 'a second new review still waits');
        const review = f.snapshot();
        await f.submit();
        assert.equal(f.requests.length, 4, 'the lock still allows one save');
        if (outcome === 'success') { f.requests[1].resolve({count: 1}); }
        else { f.requests[1].reject(Error('first save failed')); }
        await first;
        assert.deepEqual(f.apply(), READY);
        assert.deepEqual(f.snapshot(), review, 'the end of the earlier save leaves the new review alone');
        const second = f.submit();
        assert.deepEqual(f.requests[4].body, {cast: 'CastB', mapping: {ThirdHero: 'CastBVoice'}, book_token: 'reviewed'});
        f.requests[4].resolve({count: 1});
        await second;
        assert.match(f.snapshot()[1], /Applied 1 voice/);
        assert.deepEqual(f.apply(), READY);
    });
}

test('a review whose match ends after the earlier save is ready', async () => {
    const f = setup();
    await settle(f.matchOpenBook(), 'FirstHero');
    const first = f.submit();
    const second = f.matchOpenBook();
    f.requests[1].resolve({count: 1});
    await first;
    await settle(second, 'SecondHero');
    assert.deepEqual(f.apply(), READY);
});

test('a failed save leaves its own review ready to retry', async () => {
    const f = setup();
    await settle(f.matchOpenBook(), 'Hero');
    const failed = f.submit();
    f.requests[1].reject(Error('offline'));
    await failed;
    assert.match(f.snapshot()[1], /offline/);
    assert.deepEqual(f.apply(), READY);
    const retry = f.submit();
    f.requests[2].resolve({count: 1});
    await retry;
    assert.match(f.snapshot()[1], /Applied 1 voice/);
});

test('a new review waits until the voice cards show the earlier save', async () => {
    for (const fail of [false, true]) {
        const f = setup();
        let finish;
        f.ui.loadVoices = () => new Promise((resolve, reject) => { finish = fail ? () => reject(Error('reload failed')) : resolve; });
        await settle(f.matchOpenBook(), 'FirstHero');
        const first = f.submit();
        f.requests[1].resolve({count: 1});
        while (!finish) { await Promise.resolve(); }
        await settle(f.matchOpenBook(), 'SecondHero');
        assert.deepEqual(f.apply(), WAITING);
        finish();
        await first;
        assert.deepEqual(f.apply(), READY);
    }
});

test('a save for one book and a save for several books do not hold each other', async () => {
    const f = setup();
    await settle(f.matchOpenBook(), 'OpenHero');
    const single = f.submit();
    await settle(f.match('Saved'), 'SavedHero');
    assert.deepEqual(f.apply(), READY);
    const bulk = f.submit();
    await settle(f.matchOpenBook(), 'NextHero');
    assert.deepEqual(f.apply(), WAITING);
    f.requests[3].resolve({results: [{name: 'Saved', count: 1}]});
    await bulk;
    assert.deepEqual(f.apply(), WAITING, 'the end of the bulk save does not free the single-book review');
    f.requests[1].resolve({count: 1});
    await single;
    assert.deepEqual(f.apply(), READY);
});
