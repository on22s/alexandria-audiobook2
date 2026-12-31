// Run one order of clicks and replies, and check after each step that the cast panel shows the view the user opened last.
const assert = require('node:assert/strict');
const {setup} = require('./cast_panel_page.cjs');

const VIEWS = {members: 'Cast members', form: 'btn-cast-save-submit', review: 'btn-cast-apply-submit', picker: 'cast-bulk-list',
    'bulk review': 'btn-cast-apply-bulk-submit', match: 'Matching characters'};
const LIBRARY = {shared: [], current_characters: [{name: 'Hero', line_count: 30}],
    casts: ['CastA', 'CastB'].map(name => ({name, members: [{name, key: name + 'Voice'}]}))};

async function run(steps) {
    const f = setup(), matches = [], saves = [];
    let cardsFail = false, view = 'members', isSpent = true, current = null;
    f.ui.loadVoices = async () => {
        const fail = cardsFail;
        await f.ui.loadCastLibrary();
        if (fail) { throw Error('cards unavailable'); }
    };
    const pause = () => new Promise(resolve => setImmediate(resolve));
    // `isSpent`: a reload may replace this view. `current`: the match that this view waits for.
    const show = (name, spent = false, match = null) => { view = name; isSpent = spent; current = match; };
    const start = (match, next) => { matches.push({...match, next}); show('match', false, match.resolve); };

    const actions = {
        review: () => start(f.matchOpenBook(), 'review'),
        'bulk review'() { f.ui.openCastApplyBulk(); start(f.match('Saved'), 'bulk review'); },
        form() { f.ui.openCastSave(); show('form'); },
        picker() { f.ui.openCastApplyBulk(); show('picker'); },
        cancel() {
            // The page has no Cancel button while a match loads.
            if (!f.snapshot()[0].includes('onclick="renderCastMembers()"')) { return; }
            f.ui.renderCastMembers();
            show('members', true);
        },
        'other cast'() { f.change(f.ui._selectedCast === 'CastA' ? 'CastB' : 'CastA'); show('members', true); },
        reload() { f.ui.loadCastLibrary(); },
        'reload ends'() {
            const read = f.reads.at(-1);
            f.reads.forEach(({resolve}) => resolve(LIBRARY));  // the page ignores all but the newest
            if (read && !read.ended && isSpent) { show('members', true); }
            f.reads.forEach(item => { item.ended = true; });
        },
        async 'match ends'(works = true) {
            const match = matches.shift();
            if (!match) { return; }
            const books = match.body.script_names || [];
            if (works) {
                match.resolve({book_count: 1, book_token: 'reviewed', book_tokens: Object.fromEntries(books.map(name => [name, 'reviewed'])),
                    proposals: [{character: 'Hero', line_count: 2, match: {key: match.body.name + 'Voice', exact: true}}]});
            } else { match.reject(Error('match failed')); }
            if (current === match.resolve) { if (works) { show(match.next); } else { show('members', true); } }
        },
        'match fails': () => actions['match ends'](false),
        apply() {
            if (view !== 'review' || f.apply().disabled) { return; }
            const panel = f.snapshot()[0];
            f.submit();
            saves.push({request: f.requests.at(-1), panel, button: f.snapshot()[2]});
        },
        async 'save ends'(fail = false) {
            const save = saves.shift();
            if (!save) { return; }
            cardsFail = fail;
            const isOpen = f.snapshot()[2] === save.button, told = f.toasts.length;
            save.request.resolve({count: 1});
            await pause();
            const messages = [f.snapshot()[1], ...f.toasts.slice(told).map(toast => toast.message)].join('\n');
            assert.match(messages, /Applied 1 voice/);
            if (isOpen) { isSpent = true; }
        },
        'save ends, cards fail': () => actions['save ends'](true),
    };

    f.ui.loadCastLibrary();
    await actions['reload ends']();
    await pause();
    for (const step of steps) {
        const before = f.snapshot()[0], shown = view;
        await actions[step]();
        await pause();
        const html = f.snapshot()[0];
        assert.equal(Object.keys(VIEWS).find(name => html.includes(VIEWS[name])), view, `after "${step}"`);
        if (/^(reload|match|save)/.test(step) && view === shown && view !== 'members') { assert.equal(html, before, `"${step}" leaves the ${view} alone`); }
        const messages = [f.snapshot()[1], ...f.toasts.map(toast => toast.message)].join('\n');
        assert.doesNotMatch(messages, /Applying cast voices failed/, 'every save here works');
    }
}

run(JSON.parse(process.argv[3])).catch(error => { console.error(error); process.exitCode = 1; });
