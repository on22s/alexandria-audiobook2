// Run one order of clicks, replies and changes in another tab. After each step, check the view, its message and the voice it selects.
const assert = require('node:assert/strict');
const {setup} = require('./cast_panel_page.cjs');

const MESSAGES = {stale: /^<i class="fas fa-times[^>]*><\/i>The cast or book changed\. Reopen Apply cast[^<]*$/, failed: /^<i class="fas fa-times[^>]*><\/i>Matching cast voices[^<]* failed/,
    applied: /^<i class="fas fa-check[^>]*><\/i>Applied/, '': /^$/};
const VIEWS = {members: 'Cast members', form: 'btn-cast-save-submit', picker: 'cast-bulk-list', match: 'Matching characters',
    review: 'btn-cast-apply-submit', 'bulk review': 'btn-cast-apply-bulk-submit', result: 'Applied to 1 book'};

async function run(steps) {
    const f = setup(), matches = [], saves = [];
    // What the server has now. The page knows only what its last reload read.
    const server = {own: false, shared: false, lines: 30};
    const getLibrary = () => ({current_characters: [{name: 'Hero', line_count: server.lines}], shared: server.shared ? [{key: 'hero', name: 'Hero'}] : [],
        casts: [{name: 'CastA', members: [{key: 'CastAVoice', name: 'CastA'}, ...(server.own ? [{key: 'hero', name: 'Hero'}] : [])]}]});
    let known, version = 0, message = '';
    // `spent`: a reload may replace this view. `match`: the match that it waits for or shows.
    let view = {name: 'members', spent: true};
    const pause = () => new Promise(resolve => setImmediate(resolve));
    const showMembers = () => { view = {name: 'members', spent: true}; };
    const clearError = () => { if (message !== 'applied') { message = ''; } };
    const start = (request, next) => {
        clearError();
        const match = {...request, next, version};
        matches.push(match);
        view = {name: 'match', match};
    };

    const actions = {
        review: () => start(f.matchOpenBook(), 'review'),
        'bulk review'() { f.ui.openCastApplyBulk(); start(f.match('Saved'), 'bulk review'); },
        form() { f.ui.openCastSave(); view = {name: 'form'}; },
        picker() { f.ui.openCastApplyBulk(); clearError(); view = {name: 'picker'}; },
        cancel() { f.ui.renderCastMembers(); showMembers(); },
        'own voice changes'() { server.own = !server.own; },
        'shared voice changes'() { server.shared = !server.shared; },
        'lines change'() { server.lines++; },
        async reload() {
            f.ui.loadCastLibrary();
            f.reads.at(-1).resolve(getLibrary());
            await pause();
            const last = known;
            known = {...server};
            const voices = !!last && (last.own !== known.own || last.shared !== known.shared);
            if (voices) { version++; }
            const isReview = view.name.endsWith('review');
            if (view.spent) { showMembers(); } else if (last.lines !== known.lines || (voices && isReview)) {
                if ((view.name === 'match' || isReview) && !view.saving) { message = 'stale'; }
                showMembers();
            }
        },
        async 'match ends'(works = true, manual = false) {
            const match = matches.shift();
            if (!match) { return; }
            const source = server.own ? 'cast' : server.shared ? 'shared' : null;
            const choices = [{key: 'CastAVoice', name: 'CastA', source: 'cast'}];
            if (source) { choices.push({key: 'hero', name: 'Hero', source}); }
            const books = match.body.script_names || [];
            if (works) {
                const proposal = manual ? {character: 'Xylophone', line_count: 2, match: null}
                    : {character: 'Hero', line_count: 2, match: source && {key: 'hero', name: 'Hero', source, exact: true}};
                match.resolve({book_count: 1, book_token: 'reviewed', book_tokens: Object.fromEntries(books.map(name => [name, 'reviewed'])),
                    proposals: [proposal], choices: manual ? choices : undefined});
            } else { match.reject(Error('match failed')); }
            await match.done;
            if (view.match !== match) { return; }
            if (match.version !== version) { showMembers(); message = 'stale'; }
            else if (!works) { showMembers(); message = 'failed'; }
            else if (manual) { view = {name: match.next, match, choice: [], choices}; }
            else { view = {name: match.next, match, choice: source ? [`Hero (${source})`] : []}; }
        },
        'manual match ends': () => actions['match ends'](true, true),
        'match fails': () => actions['match ends'](false),
        apply() {
            if (!view.choice?.length || f.apply().disabled) { return; }
            f.submit();
            view.saving = true;
            saves.push({view, request: f.requests.at(-1)});
        },
        async 'save ends'() {
            const save = saves.shift();
            if (!save) { return; }
            const isBulk = save.view.name === 'bulk review', hasLeft = view !== save.view, told = f.toasts.length;
            save.request.resolve(isBulk ? {results: [{name: 'Saved', count: 1}]} : {count: 1});
            await pause();
            save.view.saving = false;
            if (!hasLeft) {
                message = 'applied';
                if (isBulk) { view = {name: 'result'}; } else { view.spent = true; }
            }
            assert.equal(f.toasts.length - told, hasLeft ? 1 : 0, 'only a save that lost its view ends in a toast');
        },
    };

    await actions.reload();
    for (const step of steps) {
        await actions[step]();
        await pause();
        const [html, status] = f.snapshot();
        assert.equal(Object.keys(VIEWS).find(name => html.includes(VIEWS[name])), view.name, `the view after "${step}"`);
        assert.match(status, MESSAGES[message], `the message after "${step}"`);
        if (view.choice) {
            const choice = Array.from(html.matchAll(/<option value="[^"]*" selected>([^<]*)</g), row => row[1]);
            assert.deepEqual(choice, view.choice, `the voice after "${step}" is the one that the server matched`);
            const keys = Array.from(html.matchAll(/<option value="([^"]+)"/g), row => row[1]);
            assert.equal(new Set(keys).size, keys.length, 'each submitted key must identify just one option');
            assert.ok(keys.includes('CastAVoice'), 'an unrelated cast member stays available');
            if (view.choices) {
                const offered = Array.from(html.matchAll(/<option value="([^"]+)" >([^<]+)</g), row => [row[1], row[2]]);
                assert.deepEqual(offered, view.choices.map(m => [m.key, `${m.name} (${m.source})`]));
            }
        }
    }
}

run(JSON.parse(process.argv[3])).catch(error => { console.error(error); process.exitCode = 1; });
