// A late reload or match never replaces a view that the user opened since, and never hides a save that worked (#4675).
const assert = require('node:assert/strict');
const {test} = require('node:test');
const {setup, settle} = require('./cast_panel_page.cjs');

const HERO = [{name: 'Hero', line_count: 30}];
const APPLIED = '<i class="fas fa-check text-success me-1"></i>Applied 1 voice';
const RELOAD_FAILED = 'Voice reload failed. Check the current book and saved voices before retrying. '
    + 'Review any unsaved edits shown in Voices. Details: cards unavailable';

const getLibrary = ({casts = ['CastA', 'CastB'], characters = HERO} = {}) => ({shared: [], current_characters: characters,
    casts: casts.map(name => ({name, members: [{name, key: name + 'Voice'}]}))});

function getView(f) {
    const html = f.snapshot()[0];
    const views = {members: 'Cast members', form: 'btn-cast-save-submit', review: 'btn-cast-apply-submit', picker: 'cast-bulk-list',
        'bulk review': 'btn-cast-apply-bulk-submit', match: 'Matching characters'};
    return Object.keys(views).find(view => html.includes(views[view]));
}

// The page asks for the library some steps after a click or a reply. A page that never asks must fail here, not hang.
async function waitForRead(f, count) {
    for (let step = 0; step < 50 && f.reads.length < count; step++) { await Promise.resolve(); }
    assert.equal(f.reads.length, count, 'the page must reload the cast library');
    assert.equal(f.reads.at(-1).path, '/api/voice_library');
    return f.reads.at(-1);
}

// The page with its member list. loadVoices() reloads the real library first, and then the voice cards.
async function openPage({failCards = null} = {}) {
    const f = setup();
    f.ui.loadVoices = async () => {
        await f.ui.loadCastLibrary();
        if (failCards) { throw failCards; }
    };
    const first = f.ui.loadCastLibrary();
    f.reads[0].resolve(getLibrary());
    await first;
    assert.equal(getView(f), 'members');
    return f;
}

// A save of a cast to the open book that worked. The library reload after it still runs.
async function startReload(options) {
    const f = await openPage(options);
    await settle(f.matchOpenBook(), 'Hero');
    const done = f.submit();
    f.requests.at(-1).resolve({count: 1});
    const read = await waitForRead(f, 2);
    assert.equal(getView(f), 'review');
    assert.equal(f.snapshot()[1], APPLIED);
    return {f, done, read};
}

const OPEN = {
    review: f => settle(f.matchOpenBook(), 'SecondHero'),
    match: f => { f.matchOpenBook(); },
    form: f => { f.ui.openCastSave(); },
    picker: f => { f.ui.openCastApplyBulk(); },
    // The user reaches a bulk match through the book picker.
    'bulk review': f => { f.ui.openCastApplyBulk(); return settle(f.match('Saved'), 'SavedHero'); },
    'bulk match': f => { f.ui.openCastApplyBulk(); f.match('Saved'); },
};

for (const [name, open] of Object.entries(OPEN)) {
    test(`a ${name} that opens during the reload after a save stays`, async () => {
        const {f, done, read} = await startReload();
        await open(f);
        const view = f.snapshot()[0];
        assert.equal(getView(f), name.replace('bulk match', 'match'));
        read.resolve(getLibrary());
        await done;
        assert.equal(f.snapshot()[0], view);
        assert.deepEqual(f.toasts, []);
        // A second reload, for example after a visit to another tab, leaves the view alone too.
        const again = f.ui.loadCastLibrary();
        (await waitForRead(f, 3)).resolve(getLibrary());
        await again;
        assert.equal(f.snapshot()[0], view);
    });
}

test('a match that ends after the reload still shows its review, and Apply works', async () => {
    for (const [start, view] of [[f => f.matchOpenBook(), 'review'], [f => f.match('Saved'), 'bulk review']]) {
        const {f, done, read} = await startReload();
        const match = start(f);
        read.resolve(getLibrary());
        await done;
        await settle(match, 'SecondHero');
        assert.equal(getView(f), view);
        assert.match(f.snapshot()[0], /SecondHero/);
        assert.deepEqual(f.apply(), {disabled: false, note: ''});
    }
});

test('a review that opens before the page asks for the library stays too', async () => {
    const f = await openPage();
    let endFlush;
    // The app first saves open voice edits, and then asks for the library.
    f.ui.loadVoices = async () => { await new Promise(resolve => { endFlush = resolve; }); await f.ui.loadCastLibrary(); };
    await settle(f.matchOpenBook(), 'Hero');
    const done = f.submit();
    f.requests.at(-1).resolve({count: 1});
    for (let step = 0; step < 50 && !endFlush; step++) { await Promise.resolve(); }
    await settle(f.matchOpenBook(), 'SecondHero');
    const view = f.snapshot()[0];
    endFlush();
    (await waitForRead(f, 2)).resolve(getLibrary());
    await done;
    assert.equal(f.snapshot()[0], view);
});

test('the member list replaces a review after its own save', async () => {
    const {f, done, read} = await startReload();
    read.resolve(getLibrary());
    await done;
    assert.equal(getView(f), 'members');
    assert.equal(f.snapshot()[1], APPLIED);
});

test('a reload replaces a view whose cast, book or characters changed', async () => {
    const more = [...HERO, {name: 'Friend', line_count: 2}];
    for (const [change, library] of [
        [() => {}, {characters: more}],
        [() => {}, {characters: [{name: 'Hero', line_count: 31}]}],
        [() => {}, {casts: ['CastB']}],
        [f => { f.ui._selectedCast = 'CastB'; }, {}],
        [f => { f.ui.currentBookFilename = 'Other'; }, {}],
        [f => { f.ui._bookSelectionEpoch = 7; }, {}],
    ]) {
        for (const open of Object.values(OPEN)) {
            const f = await openPage();
            await open(f);
            change(f);
            const done = f.ui.loadCastLibrary();
            f.reads.at(-1).resolve(getLibrary(library));
            await done;
            assert.equal(getView(f), 'members', `${change} ${JSON.stringify(library)} ${open}`);
        }
    }
});

test('a failed match returns to the member list, and the next reload redraws that list', async () => {
    const f = await openPage();
    await settle(f.matchOpenBook());
    assert.equal(getView(f), 'members');
    assert.match(f.snapshot()[1], /Matching cast voices failed/);
    const done = f.ui.loadCastLibrary(), library = getLibrary();
    library.casts[0].members[0].name = 'New member';
    f.reads.at(-1).resolve(library);
    await done;
    assert.match(f.snapshot()[0], /New member/);
});

test('a late match cannot reopen a review after a roster change closes the spinner', async () => {
    for (const character of ['Hero', undefined]) {
        const f = await openPage();
        const stale = f.matchOpenBook();
        const done = f.ui.loadCastLibrary();
        f.reads.at(-1).resolve(getLibrary({characters: [...HERO, {name: 'Friend', line_count: 2}]}));
        await done;
        assert.equal(getView(f), 'members');
        const current = f.snapshot();
        await settle(stale, character);
        assert.deepEqual(f.snapshot(), current);
        await settle(f.matchOpenBook(), 'Friend');
        assert.match(f.snapshot()[0], /Friend/);
    }
});

test('removing a selected cast member closes a review of that cast', async () => {
    const f = await openPage();
    await settle(f.matchOpenBook(), 'Hero');
    const current = f.snapshot();
    const library = getLibrary();
    library.casts[1].members = [];
    const other = f.ui.loadCastLibrary();
    f.reads.at(-1).resolve(library);
    await other;
    assert.deepEqual(f.snapshot(), current);
    library.casts[0].members = [];
    const selected = f.ui.loadCastLibrary();
    f.reads.at(-1).resolve(library);
    await selected;
    assert.equal(getView(f), 'members');
});

test('a save that only teaches the cast a new label keeps the view that the user opened since', async () => {
    for (const [name, open] of Object.entries(OPEN)) {
        const {f, done, read} = await startReload();
        await open(f);
        const view = f.snapshot()[0], library = getLibrary();
        // The server adds the applied name to `known_as`, and may count the lines again.
        for (const cast of library.casts) { Object.assign(cast.members[0], {known_as: [cast.name, 'Hero'], line_count: 30}); }
        library.shared = [];
        read.resolve(library);
        await done;
        assert.equal(f.snapshot()[0], view, name);
    }
});

test('a new voice in the cast closes a review, but not a form, a picker or a match that still loads', async () => {
    for (const source of ['members', 'shared']) {
        for (const [name, open] of Object.entries(OPEN)) {
            const f = await openPage();
            await open(f);
            const view = f.snapshot()[0], library = getLibrary();
            const list = source === 'shared' ? library.shared : library.casts[0].members;
            list.push({name: 'Narrator', key: 'narrator'});
            const done = f.ui.loadCastLibrary();
            f.reads.at(-1).resolve(library);
            await done;
            if (name.endsWith('review')) { assert.equal(getView(f), 'members', name); } else { assert.equal(f.snapshot()[0], view, name); }
        }
    }
});

test('a review that opens after a new voice arrived survives the next reload', async () => {
    const f = await openPage();
    f.ui.openCastSave();
    const library = getLibrary();
    library.shared.push({name: 'Narrator', key: 'narrator'});
    for (const open of [() => {}, OPEN.review]) {
        await open(f);
        const view = f.snapshot()[0], done = f.ui.loadCastLibrary();
        f.reads.at(-1).resolve(library);
        await done;
        assert.equal(f.snapshot()[0], view);
    }
});

test('only a change to the voices of the selected cast closes its review', async () => {
    for (const [cast, change, closes] of [
        ['CastB', library => { library.casts[1].members = []; }, true],
        ['CastB', library => { library.casts[1].members[0].key = 'other'; }, true],
        ['CastB', library => { library.casts[1].members[0].name = 'Other'; }, true],
        ['CastB', library => { library.casts[0].members = []; }, false],
        ['CastB', () => {}, false],
    ]) {
        const f = await openPage(), library = getLibrary();
        f.change(cast);
        await settle(f.matchOpenBook(), 'Hero');
        const view = f.snapshot()[0];
        change(library);
        const done = f.ui.loadCastLibrary();
        f.reads.at(-1).resolve(library);
        await done;
        if (closes) { assert.equal(getView(f), 'members', `${change}`); } else { assert.equal(f.snapshot()[0], view, `${change}`); }
    }
});

test('a pending cast match cannot preselect the shared narrator after the cast narrator is removed', async () => {
    for (const bulk of [false, true]) {
        for (const change of ['remove', 'restore', 'labels']) {
            const f = await openPage();
            const narrator = {key: 'narrator', name: 'Narrator'};
            const reload = async members => {
                const library = getLibrary({characters: [{name: 'Narrator', line_count: 30}]});
                library.shared = [narrator];
                library.casts[0].members = members;
                const done = f.ui.loadCastLibrary();
                f.reads.at(-1).resolve(library);
                await done;
            };
            const match = async () => {
                if (bulk) { await f.ui.openCastApplyBulk(); return f.match('Saved'); }
                return f.matchOpenBook();
            };
            const reply = async (request, source) => {
                request.resolve({
                    book_count: 1, book_token: 'reviewed', book_tokens: {Saved: 'reviewed'},
                    proposals: [{character: 'Narrator', line_count: 30, match: {...narrator, source, exact: true}}],
                });
                await request.done;
            };
            await reload([narrator]);
            const pending = await match();
            await reload(change === 'labels' ? [{...narrator, known_as: ['Reader'], line_count: 60}] : []);
            if (change === 'restore') { await reload([narrator]); }
            assert.equal(getView(f), 'match');
            await reply(pending, 'cast');
            if (change === 'labels') {
                assert.equal(getView(f), bulk ? 'bulk review' : 'review');
                assert.match(f.snapshot()[0], /selected>Narrator \(cast\)/);
            } else {
                assert.equal(getView(f), 'members');
                assert.match(f.snapshot()[1], /The cast or book changed/);
                const source = change === 'restore' ? 'cast' : 'shared';
                await reply(await match(), source);
                assert.equal(getView(f), bulk ? 'bulk review' : 'review');
                assert.ok(f.snapshot()[0].includes(`selected>Narrator (${source})`));
            }
        }
    }
});

test('a library without casts still loads', async () => {
    const f = await openPage(), done = f.ui.loadCastLibrary();
    f.reads.at(-1).resolve({shared: [], casts: [], current_characters: HERO});
    await done;
    assert.match(f.snapshot()[0], /No casts yet/);
});

test('voices of a book with new text close a review of the old text, and nothing else', async () => {
    const STALE = /The cast or book changed\. Reopen Apply cast/;
    for (const [name, open] of [['members', () => {}], ...Object.entries(OPEN)]) {
        const f = await openPage();
        f.publishVoices('token');
        await open(f);
        const page = f.snapshot().slice(0, 2);
        f.publishVoices('token', 'revision 2');
        assert.deepEqual(f.snapshot().slice(0, 2), page, name);
        f.publishVoices('newer text');
        if (name === 'review' || name === 'match') {
            assert.equal(getView(f), 'members', name);
            assert.match(f.snapshot()[1], STALE);
        } else { assert.deepEqual(f.snapshot().slice(0, 2), page, name); }
    }
    // Another view came after the review. The review is no longer on the page, so nothing closes.
    for (const next of [f => f.ui.openCastApplyBulk(), f => f.ui.renderCastMembers()]) {
        const f = await openPage();
        await OPEN.review(f);
        next(f);
        const page = f.snapshot().slice(0, 2);
        f.publishVoices('newer text');
        assert.deepEqual(f.snapshot().slice(0, 2), page, `${next}`);
    }
});

test('the first voices of a page, and voices without the cast panel, still load', async () => {
    const f = await openPage();
    f.ui._voiceSaveSnapshot = null;
    f.publishVoices('token');
    f.ui.dismissStaleCastApplyView = undefined;
    f.publishVoices('newer text');
    assert.equal(f.ui._voiceSaveSnapshot.book_token, 'newer text');
});

test('a late match never replaces the Save to cast form', async () => {
    for (const start of [f => f.matchOpenBook(), f => f.match('Saved')]) {
        for (const character of ['Hero', undefined]) {
            for (const characters of [HERO, []]) {
                const f = await openPage();
                const match = start(f);
                f.ui._voiceLibrary.current_characters = characters;
                f.ui.openCastSave();
                const page = f.snapshot().slice(0, 2);
                assert.match(page[0], characters.length ? /btn-cast-save-submit/ : /No characters in the current book/);
                await settle(match, character);
                assert.deepEqual(f.snapshot().slice(0, 2), page);
                assert.deepEqual(f.toasts, []);
            }
        }
    }
});

test('a reload replaces the note that the book has no characters, which has no Cancel button', async () => {
    const f = await openPage();
    f.ui._voiceLibrary.current_characters = [];
    f.ui.renderCastMembers();
    f.ui.openCastSave();
    assert.match(f.snapshot()[0], /No characters in the current book/);
    const done = f.ui.loadCastLibrary();
    f.reads.at(-1).resolve(getLibrary({characters: []}));
    await done;
    assert.equal(getView(f), 'members');
});

test('a match that no longer fits its book gives the panel back and says so', async () => {
    for (const character of ['Hero', undefined]) {
        const f = await openPage();
        const match = f.matchOpenBook();
        f.ui._voiceSaveSnapshot = {book_token: 'newer text'};
        await settle(match, character);
        assert.equal(getView(f), 'members', 'the spinner must not stay');
        assert.match(f.snapshot()[1], /The cast or book changed\. Reopen Apply cast/);
    }
});

test('a save that worked stays a success on the page if the voice cards do not reload', async () => {
    const {f, done, read} = await startReload({failCards: Error('cards unavailable')});
    read.resolve(getLibrary());
    await done;
    const status = f.snapshot()[1];
    assert.ok(status.startsWith(APPLIED), status);
    assert.equal(status.split(RELOAD_FAILED).length, 2, status);
    assert.doesNotMatch(status, /Applying cast voices failed|fa-times/);
    assert.deepEqual(f.toasts, []);
    await settle(f.matchOpenBook(), 'NextHero');
    assert.deepEqual(f.apply(), {disabled: false, note: ''}, 'the lock is free again');
});

test('the notes of the save stay beside a failed reload', async () => {
    const f = await openPage({failCards: Error('cards unavailable')});
    await settle(f.matchOpenBook(), 'Hero');
    const done = f.submit();
    f.requests.at(-1).resolve({count: 1, warnings: ['Label not saved']});
    (await waitForRead(f, 2)).resolve(getLibrary());
    await done;
    const status = f.snapshot()[1];
    assert.ok(status.startsWith(APPLIED), status);
    assert.ok(status.indexOf('Label not saved') < status.indexOf(RELOAD_FAILED) && status.includes('Label not saved'), status);
});

test('a reload that a newer change replaced does not hide the save', async () => {
    const {f, done, read} = await startReload({failCards: Object.assign(Error('superseded'), {voiceLoadObsolete: true})});
    read.resolve(getLibrary());
    await done;
    const status = f.snapshot()[1];
    assert.ok(status.startsWith(APPLIED), status);
    assert.match(status, /The Voices display refresh was superseded by a newer local change/);
    assert.doesNotMatch(status, /failed/);
});

test('a failed reload does not remove a newer message from the status line', async () => {
    const {f, done, read} = await startReload({failCards: Error('cards unavailable')});
    f.ui.setCastStatus('Cast member removal failed', true);
    assert.doesNotMatch(f.snapshot()[1], /Applied 1 voice/, 'a new message replaces the old one');
    read.resolve(getLibrary());
    await done;
    assert.match(f.snapshot()[1], /Cast member removal failed.*Voice reload failed/);
});

test('a failed reload is told in a toast if the user opened another view since', async () => {
    for (const [name, open] of Object.entries(OPEN)) {
        const {f, done, read} = await startReload({failCards: Error('cards unavailable')});
        await open(f);
        const page = f.snapshot().slice(0, 2);
        read.resolve(getLibrary());
        await done;
        assert.deepEqual(f.toasts, [{message: RELOAD_FAILED, type: 'warning', lasting: true}], name);
        assert.deepEqual(f.snapshot().slice(0, 2), page, name);
    }
});

// The Save to cast form. The stand-in page has no table, so the test ticks the rows.
async function submitForm() {
    const f = await openPage();
    f.ui.openCastSave();
    const form = f.elements['cast-panel'].firstElementChild;
    f.elements['btn-cast-save-submit'] = {disabled: false, get isConnected() { return form.isConnected; }};
    const select = f.ui.document.querySelectorAll;
    f.ui.document.querySelectorAll = selector => selector === '.cast-save-check:checked' ? [{dataset: {name: 'Hero'}}]
        : selector === '.cast-save-scope' ? [] : select(selector);
    const done = f.ui.submitCastSave(), request = f.requests.at(-1);
    assert.equal(request.path, '/api/voice_library/save');
    return {f, done, reply: () => request.resolve({saved: {cast: ['Hero'], shared: []}})};
}

test('the member list replaces the Save to cast form after its own save', async () => {
    const {f, done, reply} = await submitForm();
    reply();
    (await waitForRead(f, 2)).resolve(getLibrary());
    await done;
    assert.equal(getView(f), 'members');
    assert.match(f.snapshot()[1], /Saved 1 to cast/);
});

test('a view that opens while the Save to cast form saves or reloads stays', async () => {
    for (const [name, open] of Object.entries(OPEN)) {
        for (const during of ['save', 'reload']) {
            const {f, done, reply} = await submitForm();
            if (during === 'save') { await open(f); }
            reply();
            const read = await waitForRead(f, 2);
            if (during === 'reload') { await open(f); }
            const view = f.snapshot()[0];
            read.resolve(getLibrary());
            await done;
            assert.equal(f.snapshot()[0], view, `${name} during the ${during}`);
        }
    }
});
