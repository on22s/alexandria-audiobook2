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

const STALE = '<i class="fas fa-times text-danger me-1"></i>The cast or book changed. Reopen Apply cast before submitting these matches.';
const MORE = [...HERO, {name: 'Friend', line_count: 2}];

async function reload(f, library = getLibrary()) {
    const done = f.ui.loadCastLibrary();
    f.reads.at(-1).resolve(library);
    await done;
}

test('a new match clears the error of the match before it', async () => {
    const drop = async (f, start) => {
        const match = start(f), library = getLibrary();
        library.shared.push({name: 'Narrator', key: 'narrator'});
        await reload(f, library);
        await settle(match, 'Hero');
    };
    for (const start of [f => f.matchOpenBook(), f => f.match('Saved')]) {
        for (const [fail, error] of [[drop, /The cast or book changed/], [(f, begin) => settle(begin(f)), /failed/],
            [f => reload(f, getLibrary({characters: MORE})), null]]) {
            const f = await openPage();
            if (error === null) { start(f); }  // the reload drops a match that still loads
            await fail(f, start);
            assert.match(f.snapshot()[1], error ?? /The cast or book changed/);
            const match = start(f);
            assert.equal(f.snapshot()[1], '', 'the old error must not stand above the new match');
            await settle(match, 'Hero');
            assert.match(getView(f), /review/);
            assert.equal(f.snapshot()[1], '');
            // An error of the new match is still told.
            await settle(start(f));
            assert.match(f.snapshot()[1], /failed/);
        }
    }
});

test('the list of books clears an old error too, and a result stays above any new match', async () => {
    const f = await openPage();
    await settle(f.match('Saved'));
    assert.match(f.snapshot()[1], /failed/);
    f.ui.openCastApplyBulk();
    assert.equal(f.snapshot()[1], '');
    const notes = APPLIED + f.ui.getCastApplyWarningsHtml({warnings: ['Label not saved']});
    for (const open of Object.values(OPEN)) {
        f.ui.setCastStatus(notes);
        await open(f);
        assert.equal(f.snapshot()[1], notes, `${open}`);
    }
    f.ui.document.querySelectorAll = () => [];
    f.ui.openCastApplyBulk();
    await f.ui.openCastApplyBulkMatch();
    assert.match(f.snapshot()[1], /Select at least one book/);
});

test('a reload that closes a match or a review says so, and any other view closes without that message', async () => {
    const voice = getLibrary();
    voice.shared.push({name: 'Narrator', key: 'narrator'});
    for (const [name, open] of Object.entries(OPEN)) {
        for (const [library, closes] of [
            [getLibrary({characters: MORE}), true],
            [getLibrary({characters: [{name: 'Hero', line_count: 31}]}), true],
            [getLibrary({casts: ['CastB']}), true],
            [voice, name.endsWith('review')],
            [getLibrary(), false],
        ]) {
            const f = await openPage();
            await open(f);
            const before = f.snapshot(), isMatch = /match|review/.test(name);
            await reload(f, library);
            assert.equal(getView(f), closes ? 'members' : name.replace('bulk match', 'match'), name);
            assert.equal(f.snapshot()[1], closes && isMatch ? STALE : before[1], name);
            assert.deepEqual(f.toasts, []);
        }
    }
});

test('a match that a reload closed stays closed when its reply arrives, and the next match opens', async () => {
    for (const start of [f => f.matchOpenBook(), f => f.match('Saved')]) {
        for (const character of ['Hero', undefined]) {
            const f = await openPage(), late = start(f);
            await reload(f, getLibrary({characters: MORE}));
            const page = f.snapshot();
            assert.equal(page[1], STALE);
            await settle(late, character);
            assert.deepEqual(f.snapshot(), page);
            await reload(f, getLibrary({characters: MORE}));
            assert.deepEqual(f.snapshot(), page, 'a later reload keeps the message');
            await settle(start(f), 'Friend');
            assert.match(f.snapshot()[0], /Friend/);
            assert.equal(f.snapshot()[1], '');
        }
    }
});

test('a reload that closes a review whose save runs leaves the message to the end of that save', async () => {
    for (const [start, reply] of [[f => f.matchOpenBook(), {count: 1}], [f => f.match('Saved'), {results: [{name: 'Saved', count: 1}]}]]) {
        const f = await openPage();
        await settle(start(f), 'Hero');
        const done = f.submit(), save = f.requests.at(-1);
        await reload(f, getLibrary({characters: MORE}));
        assert.equal(getView(f), 'members');
        assert.equal(f.snapshot()[1], '', 'nothing asks the user to submit these matches again');
        save.resolve(reply);
        await done;
        assert.equal(f.toasts.length, 1);
        assert.match(f.toasts[0].message, /Applied/);
        assert.equal(f.toasts[0].type, 'success');
    }
});

test('a review whose save worked closes without that message, also if only a later reload works', async () => {
    const f = await openPage();
    f.ui.loadVoices = async () => { throw Error('cards unavailable'); };  // it fails before it reads the library
    await settle(f.matchOpenBook(), 'Hero');
    const done = f.submit();
    f.requests.at(-1).resolve({count: 1});
    await done;
    const status = f.snapshot()[1];
    assert.ok(status.startsWith(APPLIED), status);
    assert.equal(getView(f), 'review');
    await reload(f, getLibrary({characters: MORE}));
    assert.equal(getView(f), 'members');
    assert.equal(f.snapshot()[1], status);
});

test('a second match that waits for an earlier save is still told when a reload closes it', async () => {
    for (const start of [f => f.matchOpenBook(), f => f.match('Saved')]) {
        for (const isReady of [false, true]) {
            const f = await openPage();
            await settle(start(f), 'Hero');
            f.submit();
            const second = start(f);
            if (isReady) { await settle(second, 'SecondHero'); }
            await reload(f, getLibrary({characters: MORE}));
            assert.equal(getView(f), 'members');
            assert.equal(f.snapshot()[1], STALE);
        }
    }
});

// What the select of each character offers, and what a browser shows: the last option that is marked as selected.
function getRows(f) {
    return Object.fromEntries(f.snapshot()[0].split('<tr class=').slice(1).map(row => {
        const options = Array.from(row.matchAll(/<option value="([^"]*)" ?(selected)?>([^<]*)</g), ([, key, selected, text]) => ({key, selected: !!selected, text}));
        return [row.match(/data-char="([^"]+)"/)[1], {options: options.map(option => option.text), selected: options.filter(option => option.selected).map(({key, text}) => [key, text]),
            badge: row.match(/badge [^>]*>([^<]*)</)[1]}];
    }));
}

test('manual matches offer only the narrator that Apply can save, even after another tab changes the cast', async () => {
    for (const start of [f => f.matchOpenBook(), f => f.match('Saved')]) {
        const f = await openPage();
        const narrator = {key: 'narrator', name: 'Narrator'};
        for (const source of ['shared', 'cast', 'shared']) {
            const library = getLibrary();
            library.shared = [narrator];
            library.casts[1].members.push(narrator);
            if (source === 'cast') { library.casts[0].members.push(narrator); }
            await reload(f, library);
            assert.equal(getView(f), 'members');
            const request = start(f);
            request.resolve({book_count: 1, book_tokens: {Saved: 'reviewed'}, book_token: 'reviewed',
                proposals: [{character: 'Reader', line_count: 2, match: null}]});
            await request.done;
            const row = getRows(f).Reader;
            assert.deepEqual(row.selected, []);
            assert.deepEqual(row.options.filter(text => text.startsWith('Narrator')), [`Narrator (${source})`]);
            assert.equal(f.snapshot()[0].match(/value="narrator"/g)?.length, 1);
        }
    }
});

test('a match selects the voice that the server found, also if another tab saved or removed voices', async () => {
    const shared = {key: 'narrator', name: 'Narrator', source: 'shared'}, own = {...shared, source: 'cast'};
    const extra = {key: 'extra', name: 'Extra', source: 'cast'};
    const member = {name: 'CastA', source: 'cast'};
    for (const [listed, found, offered] of [
        [[], extra, [member, extra]],               // another tab added a voice to the cast
        [[], shared, [member, shared]],             // another tab added a shared voice
        [[shared], own, [own, member]],             // the cast got its own voice for a shared name
        [[shared, own], shared, [shared, member]],  // the cast lost that voice again
        [[shared, own], own, [own, member]],        // nothing changed
    ]) {
        for (const start of [f => f.matchOpenBook(), f => f.match('Saved')]) {
            const f = await openPage(), library = getLibrary();
            library.shared = listed.filter(voice => voice.source === 'shared');
            library.casts[0].members.push(...listed.filter(voice => voice.source === 'cast'));
            await reload(f, library);
            const match = start(f);
            match.resolve({book_count: 1, book_token: 'reviewed', book_tokens: {Saved: 'reviewed'}, proposals: [
                {character: 'Hero', line_count: 9, match: {...found, exact: true}},
                {character: 'Twin', line_count: 5, match: {...found, exact: false, score: 0.8}},
                {character: 'Nobody', line_count: 1, match: null}]});
            await match.done;
            const rows = getRows(f), text = `${found.name} (${found.source})`;
            assert.deepEqual(rows.Hero.selected, [[found.key, text]]);
            assert.equal(rows.Hero.badge, 'exact');
            assert.deepEqual(rows.Twin.selected, [[found.key, text]]);
            assert.deepEqual(rows.Nobody.selected, [], 'a character without a match stays on skip');
            // A match replaces any stale voice for its key, including in the other rows.
            for (const row of Object.values(rows)) { assert.deepEqual(row.options, ['— skip —', ...offered.map(voice => `${voice.name} (${voice.source})`)]); }
            f.submit();
            assert.equal(f.requests.at(-1).body.mapping.Hero, found.key, 'Apply sends the voice that the match shows');
        }
    }
});

test('manual choices use the match snapshot when a changed voice has no proposal', async () => {
    for (const start of [f => f.matchOpenBook(), f => f.match('Saved')]) {
        const f = await openPage();
        const lib = getLibrary();
        lib.shared = [{key: 'narrator', name: 'Series narrator'}, {key: 'stale', name: 'Removed'}];
        await reload(f, lib);
        const request = start(f);
        request.resolve({book_count: 1, book_tokens: {Saved: 'reviewed'}, book_token: 'reviewed',
            proposals: [{character: 'Xylophone', line_count: 1, match: null}],
            choices: [{key: 'Narrator', name: 'Book narrator', source: 'cast'}, {key: 'witness', name: 'Witness', source: 'shared'}]});
        await request.done;
        assert.deepEqual(getRows(f).Xylophone.options, ['— skip —', 'Book narrator (cast)', 'Witness (shared)']);
        const empty = start(f);
        empty.resolve({book_count: 1, book_tokens: {Saved: 'reviewed'}, book_token: 'reviewed',
            proposals: [{character: 'Xylophone', line_count: 1, match: null}], choices: []});
        await empty.done;
        assert.deepEqual(getRows(f).Xylophone.options, ['— skip —'], 'the last voice was removed');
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
async function submitForm(page) {
    const f = page ?? await openPage();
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

const getDone = text => `<i class="fas fa-check text-success me-1"></i>${text}`;
const castC = {name: 'CastC', members: []};
// Each change of a cast: how the user starts it, what the page sends, and what it says when the server has made the change.
const CHANGES = {
    'Save to cast': {start: submitForm, path: '/api/voice_library/save', reply: {saved: {cast: ['Hero'], shared: []}}, result: getDone('Saved 1 to cast'), failed: 'Saving voices to the cast failed',
        after: library => { library.casts[0].members.push({name: 'Hero', key: 'hero'}); }, shows: /Hero/},
    'Create cast': {start: async () => {
        const f = await openPage();
        f.ui.showPresetEditor = async () => ({name: 'CastC'});
        return {f, done: f.ui.createCast()};
    }, path: '/api/voice_library/casts', reply: {}, result: getDone('Created cast "CastC"'), failed: 'Cast creation failed', after: library => { library.casts.push(castC); }, shows: /None yet/},
    'Delete cast': {start: async () => { const f = await openPage(); return {f, done: f.ui.deleteCast()}; },
        path: '/api/voice_library/casts/CastA', reply: {}, result: getDone('Cast deleted'), failed: 'Cast deletion failed', after: library => { library.casts.shift(); }, shows: /CastB/},
    'Remove from library': {start: async () => { const f = await openPage(); return {f, done: f.ui.deleteCastMember('CastA', 'CastAVoice')}; },
        path: '/api/voice_library/casts/CastA/members/CastAVoice', reply: {}, result: getDone('CastAVoice: Removed'), silent: true, failed: 'Cast member removal failed',
        after: library => { library.casts[0].members = []; }, shows: /None yet/},
};

async function startChange(change) {
    const {f, done} = await change.start();
    for (let step = 0; step < 50 && !f.requests.length; step++) { await Promise.resolve(); }
    assert.deepEqual(f.requests.map(request => request.path), [change.path]);
    return {f, done, request: f.requests[0]};
}

for (const [name, change] of Object.entries(CHANGES)) {
    test(`${name} stays a success if only the reload after it fails, and the next reload shows the change`, async () => {
        for (const [error, detail] of [[Error('library unavailable'), 'Details: library unavailable'], [new TypeError('Failed to fetch'), 'Could not reach Alexandria.']]) {
            const {f, done, request} = await startChange(change);
            request.resolve(change.reply);
            (await waitForRead(f, 2)).reject(error);
            await done;
            const status = f.snapshot()[1];
            assert.ok(status.startsWith(change.result), status);
            const note = status.slice(change.result.length);
            assert.match(note, /^<div class="alert alert-warning[^>]*>/);
            assert.ok(note.includes(detail) && note.includes('Check the current book and saved voices before retrying'), note);
            assert.doesNotMatch(status, /fa-times|(Saving|creation|deletion|removal)[^.]* failed/);
            assert.deepEqual(f.toasts, []);
            assert.equal(f.requests.length, 1, 'the page does not send the change again');
            const library = getLibrary();
            change.after(library);
            await reload(f, library);
            assert.match(f.snapshot()[0], change.shows);
            assert.equal(f.snapshot()[1], status);
        }
    });

    test(`${name} says only its result if the reload works, and still tells its own failure`, async () => {
        const {f, done, request} = await startChange(change);
        request.resolve(change.reply);
        const library = getLibrary();
        change.after(library);
        (await waitForRead(f, 2)).resolve(library);
        await done;
        assert.equal(f.snapshot()[1], change.silent ? '' : change.result);
        assert.match(f.snapshot()[0], change.shows);
        const refused = await startChange(change);
        refused.request.reject(Error('refused'));
        await refused.done;
        assert.ok(refused.f.snapshot()[1].startsWith('<i class="fas fa-times text-danger me-1"></i>' + change.failed), refused.f.snapshot()[1]);
        assert.match(refused.f.snapshot()[1], /Details: refused/);
        assert.equal(refused.f.reads.length, 1, 'nothing changed, so nothing reloads');
    });
}

test('a confirmed retry clears the old removal error and keeps any newer message', async () => {
    const change = CHANGES['Remove from library'];
    for (const newer of ['', 'A newer error']) {
        const {f, done, request} = await startChange(change);
        request.reject(Error('refused'));
        await done;
        const remove = () => f.ui.deleteCastMember('CastA', 'CastAVoice');
        f.ui.showConfirm = async () => false;
        await remove();
        assert.equal(f.requests.length, 1);
        assert.match(f.snapshot()[1], /text-danger.*Cast member removal failed.*refused/);
        f.ui.showConfirm = async () => true;
        const retry = remove();
        await new Promise(resolve => setImmediate(resolve));
        assert.equal(f.requests[1].path, change.path);
        if (newer) { f.ui.setCastStatus(newer, true); }
        const expected = newer ? f.snapshot()[1] : '';
        f.requests[1].resolve(change.reply);
        const library = getLibrary();
        change.after(library);
        (await waitForRead(f, 2)).resolve(library);
        await retry;
        assert.match(f.snapshot()[0], change.shows);
        assert.equal(f.snapshot()[1], expected);
        assert.equal(f.ui._castStatusHasError, !!newer);
    }
    const f = await openPage();
    f.ui.setCastStatus(APPLIED);
    const done = f.ui.deleteCastMember('CastA', 'CastAVoice');
    await new Promise(resolve => setImmediate(resolve));
    f.requests[0].resolve({});
    const library = getLibrary();
    change.after(library);
    (await waitForRead(f, 2)).resolve(library);
    await done;
    assert.equal(f.snapshot()[1], APPLIED);
});

test('after deletion a failed reload leaves only surviving casts and their actions', async () => {
    for (const remaining of [[], ['CastB']]) {
        for (const review of ['review', 'bulk review']) {
            const f = await openPage();
            await reload(f, getLibrary({casts: ['CastA', ...remaining]}));
            await OPEN[review](f);
            let cleared = 0;
            f.ui.clearVoiceSuggestions = () => cleared++;
            const done = f.ui.deleteCast();
            await new Promise(resolve => setImmediate(resolve));
            assert.equal(f.requests.at(-1).path, CHANGES['Delete cast'].path);
            f.requests.at(-1).resolve({});
            (await waitForRead(f, 3)).reject(Error('unavailable'));
            await done;
            assert.match(f.snapshot()[1], /Cast deleted.*Voice reload failed.*unavailable/);
            assert.deepEqual(Array.from(f.ui._voiceLibrary.casts, cast => cast.name), remaining);
            assert.doesNotMatch(f.elements['cast-select'].innerHTML, /CastA/);
            assert.equal(f.ui._selectedCast, remaining[0] ?? '');
            assert.equal(f.ui._castApplyContext, null);
            assert.equal(cleared, 1, 'clear voice suggestions for the deleted cast once');
            assert.equal(f.snapshot()[2], null, 'the old review must close');
            for (const action of ['save', 'apply', 'apply-bulk', 'delete']) {
                assert.equal(f.elements['btn-cast-' + action].disabled, !remaining.length, action);
            }
            if (remaining.length) {
                assert.match(f.elements['cast-select'].innerHTML, /value="CastB" selected/);
                assert.match(f.snapshot()[0], /CastBVoice/);
            } else {
                assert.match(f.snapshot()[0], /No casts yet/);
                await f.ui.openCastApply();
                await f.ui.openCastApplyBulk();
                assert.equal(f.requests.length, 2, 'the deleted cast cannot start another match');
            }
        }
    }
});

test('cast removal survives a failed reload superseded by another failed reload', async () => {
    const f = await openPage();
    const done = f.ui.deleteCast();
    await new Promise(resolve => setImmediate(resolve));
    f.requests.at(-1).resolve({});
    const first = await waitForRead(f, 2);
    assert.doesNotMatch(f.elements['cast-select'].innerHTML, /CastA/, 'remove the cast before waiting for either reply');
    assert.equal(f.elements['btn-cast-delete'].disabled, true, 'the removal is still pending');
    const later = f.ui.loadCastLibrary();
    (await waitForRead(f, 3)).reject(Error('later reload offline'));
    await assert.rejects(later, /later reload offline/);
    first.reject(Error('delete reload offline'));
    await done;
    assert.equal(f.ui._selectedCast, 'CastB');
    assert.doesNotMatch(f.elements['cast-select'].innerHTML, /CastA/);
    assert.equal(f.elements['btn-cast-apply'].disabled, false);
    assert.match(f.snapshot()[1], /Cast deleted.*Voice reload failed/);
    const review = f.ui.openCastApply();
    assert.deepEqual(f.requests.at(-1).body, {name: 'CastB'});
    await settle({...f.requests.at(-1), done: review}, 'Hero');
    assert.match(f.snapshot()[0], /CastB \(cast\)/);
});

test('only a retry for the same cast and member clears its own error', async () => {
    for (const [cast, key] of [['CastB', 'CastAVoice'], ['CastA', 'other']]) {
        const {f, done, request} = await startChange(CHANGES['Remove from library']);
        request.reject(Error('first refusal'));
        await done;
        const error = f.snapshot()[1];
        const other = f.ui.deleteCastMember(cast, key);
        await new Promise(resolve => setImmediate(resolve));
        f.requests.at(-1).resolve({});
        (await waitForRead(f, 2)).resolve(getLibrary());
        await other;
        assert.equal(f.snapshot()[1], error);
    }
});

test('a removal retry keeps a newer error set before confirmation or during the reload', async () => {
    const change = CHANGES['Remove from library'];
    for (const when of ['before', 'confirmation', 'reload']) {
        const {f, done, request} = await startChange(change);
        request.reject(Error('first refusal'));
        await done;
        let confirm;
        f.ui.showConfirm = () => new Promise(resolve => { confirm = resolve; });
        if (when === 'before') { f.ui.setCastStatus('Later error', true); }
        const retry = f.ui.deleteCastMember('CastA', 'CastAVoice');
        await new Promise(resolve => setImmediate(resolve));
        if (when === 'confirmation') { f.ui.setCastStatus('Later error', true); }
        confirm(true);
        await new Promise(resolve => setImmediate(resolve));
        f.requests.at(-1).resolve({});
        const read = await waitForRead(f, 2);
        if (when === 'reload') { f.ui.setCastStatus('Later error', true); }
        read.reject(Error('offline'));
        await retry;
        assert.match(f.snapshot()[1], /Later error.*Removed.*Voice reload failed/);
        assert.doesNotMatch(f.snapshot()[1], /first refusal/);
    }
});

test('a review that the reload after Save to cast closes is told beside the result of that save', async () => {
    for (const name of ['review', 'bulk review']) {
        const {f, done, reply} = await submitForm();
        await OPEN[name](f);
        reply();
        const library = getLibrary();
        library.casts[0].members.push({name: 'Hero', key: 'hero'});
        (await waitForRead(f, 2)).resolve(library);
        await done;
        assert.equal(getView(f), 'members');
        assert.equal(f.snapshot()[1], `${STALE} ${getDone('Saved 1 to cast')}`);
        await OPEN[name](f);
        assert.equal(f.snapshot()[1], '');
    }
    // An older error is not part of this save.
    const f = await openPage();
    f.ui.setCastStatus('Select at least one character.', true);
    const {done, reply} = await submitForm(f);
    reply();
    (await waitForRead(f, 2)).resolve(getLibrary());
    await done;
    assert.equal(f.snapshot()[1], getDone('Saved 1 to cast'));
});
