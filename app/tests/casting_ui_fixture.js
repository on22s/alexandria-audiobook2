const fs = require('fs'), path = require('path'), assert = require('node:assert/strict');
const root = process.argv[2], existing = fs.readFileSync(path.join(root, 'app/tests/speaker_review_ui_fixture.js'), 'utf8');
// Reuse the existing dependency-free test DOM. These checks are not browser QA.
const stop = existing.indexOf('\nconst root=process.argv[2]'); assert(stop > 0);
const {makeWindow} = new Function('require', existing.slice(0, stop) + '\nreturn {makeWindow, Element};')(require);
const html = fs.readFileSync(path.join(root, 'app/static/index.html'), 'utf8');
const start = html.indexOf('<div id="casting-tab"'); assert(start > 0);
const end = html.indexOf('<!-- Preparer Tab -->', start); assert(end > start);
const source = fs.readFileSync(path.join(root, 'app/static/js/app-casting.js'), 'utf8');
const progressComponent = (fs, path, root) => {
    const core = require(path.join(root, 'app/tests/frontend_source.cjs')).readCoreSource(path.join(root, 'app/static'));
    const start = core.indexOf('// --- Textured progress bars (#2042) ---');
    const end = core.indexOf('// --- End textured progress bars ---');
    assert(start > 0 && end > start, 'textured progress component missing');
    return core.slice(start, end);
};
const settle = async () => { for (let i = 0; i < 8; i++) { await new Promise(resolve => setImmediate(resolve)); } };
const TOKEN = 'a'.repeat(64);
const tags = (gender, ages, tones, textures = []) => ({gender, ages, tones, textures});
const VOICES = [
    {id: 'persona/dh_1/abel_1', source: 'persona', book_id: 'DH', name: 'ABEL', description: 'Young male; calm, academic.',
     ref_text: 'Hello.', preview_url: '/designed_voices/persona/dh_1/abel 1/preview.wav', audio_present: true,
     tags: tags('Male', ['Young Adult'], ['calm', 'academic'])},
    {id: 'persona/dh_1/aichel_1', source: 'persona', book_id: 'DH', name: 'AICHEL', description: 'Female; warm, polite.',
     ref_text: 'A pleasure.', preview_url: '/designed_voices/persona/dh_1/aichel_1/preview.wav', audio_present: true,
     tags: tags('Female', ['Adult'], ['warm', 'polite'], ['smooth'])},
    {id: 'persona/lotm_1/x_1', source: 'persona', book_id: 'LOTM', name: '<img src=x onerror=alert(1)>',
     description: '<script>alert(2)</script> calm', ref_text: '', preview_url: null, audio_present: false,
     tags: tags('Not specified', ['Not specified'], ['calm'])},
];
let assertions = 0;
// Values from the page's vm realm have other prototypes; compare their JSON shape.
const plain = value => value === undefined ? undefined : JSON.parse(JSON.stringify(value));
const ok = (value, message = 'expected a truthy value') => { assert.ok(value, message); assertions++; };
const eq = (a, b, message = 'values differ') => { assert.deepStrictEqual(plain(a), plain(b), message); assertions++; };

function setup({snapshotVoices = [{name: 'ADAM'}, {name: 'EVE'}], confirm = true, voices = VOICES, skipped = []} = {}) {
    const w = makeWindow(html.slice(start, end));
    const calls = [], errors = [], toasts = [];
    const marks = {'persona/dh_1/abel_1': {status: 'shortlist'}};
    const collections = [{name: 'Collection', members: [{key: 'abel', name: 'ABEL'},
        {key: 'other-generic', name: 'OTHER BOOK GENERIC', generic: true, book_id: 'another-book'}]}];
    w.API = {
        get: async url => {
            calls.push(['GET', url]);
            if (url === '/api/casting/voices') { return {voices: JSON.parse(JSON.stringify(voices)), marks: {...marks}, skipped}; }
            if (url === '/api/voice_config/snapshot') { return {book_token: TOKEN, voices: snapshotVoices}; }
            if (url === '/api/voice_library') { return {casts: collections, shared: []}; }
            if (url.startsWith('/api/casting/clone_config')) { return {config: {type: 'clone', ref_audio: 'designed_voices/x.wav'}}; }
            throw new Error('unexpected GET ' + url);
        },
        post: async (url, body) => {
            calls.push(['POST', url, body]);
            if (url === '/api/casting/marks') { const {voice_id, expected_lifecycle, ...patch} = body; return {voice_id, mark: patch}; }
            if (url === '/api/voice_library/match') { return {book_token: TOKEN, proposals: [{character: 'ADAM', match: {key: 'abel', exact: false}}]}; }
            if (url === '/api/voice_library/apply') { return {count: 1, warnings: []}; }
            if (url === '/api/voice_library/casts') { collections.push({name: body.name, members: []}); return {status: 'created'}; }
            return {status: 'ok'};
        },
    };
    w.showToast = (message, type) => toasts.push([type, message]);
    w.showActionError = (action, error) => errors.push([action, String(error?.message || error)]);
    w.showConfirm = async (message, options) => { assert.equal(typeof message, 'string'); assert.equal(typeof options, 'object'); return confirm; };
    w.stopDesignedVoicePlayback = () => {};
    w.Audio = class { constructor(src) { this.src = src; w.played.push(src); } play() { return Promise.resolve(); } pause() {} addEventListener() {} };
    w.played = [];
    w.eval(fs.readFileSync(path.join(root, 'app/static/js/app-i18n.js'), 'utf8'));
    w.eval(fs.readFileSync(path.join(root, 'app/static/js/app-casting-labels.js'), 'utf8'));
    // #2042: the review bar renders through the shared progress component.
    w.eval(progressComponent(fs, path, root));
    w.eval(source);
    return {w, calls, errors, toasts, get: id => w.document.getElementById('casting-' + id)};
}
const cards = env => env.get('results').querySelectorAll('strong');
const input = (el, value) => { el.value = value; el.dispatchEvent({type: 'input'}); };

(async () => {
    // Query parsing: fields, negation, quoted words, and unknown fields reported, not silently used.
    let env = setup();
    const q = env.w.CastingLibrary.parseQuery('gender:female tone:calm -status:reject hello "two words" foo:bar');
    eq(q.terms, [{field: 'gender', value: 'female', negate: false}, {field: 'tone', value: 'calm', negate: false},
                 {field: 'status', value: 'reject', negate: true}]);
    eq(q.words.map(word => word.value), ['hello', 'two words', 'foo:bar']);
    eq(q.unknown, ['foo']);
    eq(env.w.CastingLibrary.previewUrl('/designed_voices/persona/dh_1/abel 1/preview.wav'),
       '/designed_voices/persona/dh_1/abel%201/preview.wav');

    // Load: every voice rendered, marks applied, speakers listed.
    await env.w.loadCastingLibrary(); await settle();
    eq(cards(env).length, 3);
    ok(env.get('summary').textContent.startsWith('Showing 3 of 3'));
    // Markup injection: catalogue text stays text.
    ok(cards(env).some(n => n.textContent === '<img src=x onerror=alert(1)>'));
    eq(env.get('results').querySelectorAll('img').length, 0);
    eq(env.get('results').querySelectorAll('script').length, 0);

    // Filters: "male" must not match "female"; negation; free words; selects; chips.
    input(env.get('search'), 'gender:male'); eq(cards(env).map(n => n.textContent), ['ABEL']);
    input(env.get('search'), 'gender:female'); eq(cards(env).map(n => n.textContent), ['AICHEL']);
    input(env.get('search'), '-gender:female'); eq(cards(env).length, 2);
    input(env.get('search'), 'academic'); eq(cards(env).map(n => n.textContent), ['ABEL']);
    input(env.get('search'), 'status:shortlist'); eq(cards(env).map(n => n.textContent), ['ABEL']);
    input(env.get('search'), 'nosuch:thing'); ok(env.get('summary').textContent.includes('Unknown field: nosuch'));
    input(env.get('search'), '');
    env.get('book').value = 'LOTM'; env.get('book').dispatchEvent({type: 'change'}); eq(cards(env).length, 1);
    env.get('book').value = ''; env.get('book').dispatchEvent({type: 'change'});
    const calmChip = env.get('tones').querySelectorAll('button').find(b => b.textContent.startsWith('calm '));
    ok(calmChip && calmChip.textContent === 'calm 2', 'chip shows its count');
    calmChip.click(); eq(cards(env).length, 2);
    env.get('clear').click(); eq(cards(env).length, 3);

    // Status change posts one mark and updates the view.
    const statusSelect = env.get('results').querySelectorAll('select').find(s => s.attrs['aria-label'] === 'Review status for AICHEL');
    statusSelect.value = 'callback'; statusSelect.dispatchEvent({type: 'change'}); await settle();
    eq(env.calls.at(-1), ['POST', '/api/casting/marks', {voice_id: 'persona/dh_1/aichel_1', status: 'callback', expected_lifecycle: 'active'}]);
    eq(env.w.CastingLibrary.state().marks['persona/dh_1/aichel_1'], {status: 'callback'});

    // Use for character: fresh snapshot, server-built config, existing candidate add then select, both book-fenced.
    env.calls.length = 0;
    const castSelect = env.get('results').querySelectorAll('select').find(s => s.attrs['aria-label'] === 'Character to use ABEL for');
    castSelect.value = 'EVE';
    const use = castSelect.parentElement.querySelector('button');
    use.click(); await settle();
    eq(env.errors, []);
    eq(env.calls.map(c => c.slice(0, 2)), [
        ['GET', '/api/voice_config/snapshot'],
        ['GET', '/api/casting/clone_config?voice_id=persona%2Fdh_1%2Fabel_1&speaker=EVE'],
        ['POST', '/api/voices/EVE/candidates'],
        ['POST', `/api/voices/EVE/candidates/${env.calls[2][2].candidate_id}/select`]]);
    eq(env.calls[2][2].book_token, TOKEN);
    eq(env.calls[2][2].config, {type: 'clone', ref_audio: 'designed_voices/x.wav'});
    eq(env.calls[3][2], {book_token: TOKEN});
    ok(/^casting-[a-z0-9-]+$/.test(env.calls[2][2].candidate_id) && env.calls[2][2].candidate_id.length <= 80);
    // A voice without audio cannot be cast.
    const muteUse = env.get('results').querySelectorAll('select')
        .find(s => s.attrs['aria-label'] === 'Character to use <img src=x onerror=alert(1)> for').parentElement.querySelector('button');
    ok(muteUse.disabled);

    // A character gone from the book is refused before any write; a declined confirm writes nothing.
    env = setup({snapshotVoices: [{name: 'ADAM'}]});
    await env.w.loadCastingLibrary(); await settle();
    env.w.CastingLibrary.state().speakers = ['ADAM', 'EVE'];
    let sel = env.get('results').querySelectorAll('select').find(s => s.attrs['aria-label'] === 'Character to use ABEL for');
    env.calls.length = 0; sel.value = 'EVE'; sel.parentElement.querySelector('button').click(); await settle();
    ok(!env.calls.some(c => c[0] === 'POST'), 'no write for a missing character');
    ok(env.errors.length === 1 && env.errors[0][1].includes('no longer in the active book'));
    env = setup({confirm: false});
    await env.w.loadCastingLibrary(); await settle();
    sel = env.get('results').querySelectorAll('select').find(s => s.attrs['aria-label'] === 'Character to use ABEL for');
    env.calls.length = 0; sel.value = 'ADAM'; sel.parentElement.querySelector('button').click(); await settle();
    eq(env.calls, []);

    // Review over the filtered list (book DH: ABEL, AICHEL): starts at the first unreviewed voice;
    // keys mark and advance; typing in the notes box never marks.
    env = setup();
    await env.w.loadCastingLibrary(); await settle();
    input(env.get('search'), 'book:dh');
    env.get('review').click(); await settle();
    let r = env.w.CastingLibrary.state().review;
    eq(r.list.map(v => v.name), ['ABEL', 'AICHEL']);
    eq(r.index, 1);  // ABEL is already shortlisted
    ok(env.get('review-body').querySelectorAll('h3')[0].textContent === 'AICHEL');
    // #2042: one of the two voices in scope is reviewed, and the shared
    // renderer is what reports it (the old code wrote the track's width).
    eq(env.get('review-progress').getAttribute('aria-valuenow'), '50');
    eq(env.get('review-progress').getAttribute('aria-valuemin'), '0');
    eq(env.get('review-progress').getAttribute('aria-valuemax'), '100');
    eq(env.get('review-progress').ariaValueText, '50%');
    eq(env.get('review-progress').ariaBusy, 'false');
    env.calls.length = 0;
    env.get('review-modal').dispatchEvent({type: 'keydown', key: 'r', preventDefault() {}}); await settle();
    eq(env.calls[0], ['POST', '/api/casting/marks', {voice_id: 'persona/dh_1/aichel_1', status: 'reject', expected_lifecycle: 'active'}]);
    eq(env.w.CastingLibrary.state().review.index, 1);  // last voice: stays put
    env.calls.length = 0;
    env.w.CastingLibrary.onReviewKey({key: 's', target: {tagName: 'TEXTAREA'}}); await settle();
    eq(env.calls, []);
    // #1806: Space on a focused control keeps its native activation; it neither plays nor is prevented.
    for (const tagName of ['BUTTON', 'A', 'SELECT', 'INPUT']) {
        let prevented = false; const played = env.w.played.length;
        env.w.CastingLibrary.onReviewKey({key: ' ', target: {tagName}, preventDefault() { prevented = true; }}); await settle();
        ok(!prevented && env.w.played.length === played, `Space on a focused ${tagName} was intercepted`);
    }
    env.get('review-modal').dispatchEvent({type: 'keydown', key: 'ArrowLeft', preventDefault() {}}); await settle();
    eq(env.w.CastingLibrary.state().review.index, 0);
    env.get('review-modal').dispatchEvent({type: 'keydown', key: ' ', preventDefault() {}}); await settle();
    eq(env.w.played.at(-1), '/designed_voices/persona/dh_1/abel%201/preview.wav');
    env.get('review-modal').dispatchEvent({type: 'keydown', key: 'c', preventDefault() {}}); await settle();
    eq(env.calls.at(-1), ['POST', '/api/casting/marks', {voice_id: 'persona/dh_1/abel_1', status: 'callback', expected_lifecycle: 'active'}]);
    eq(env.w.CastingLibrary.state().review.index, 1);  // marked, then advanced
    // #2042: both voices of this book are now reviewed, and the shared renderer
    // paints the component's fill (not the track's own width).
    // (This dependency-free DOM resolves no class selector, so the renderer
    // paints the element it was handed; the browser finds the .tp-fill child.)
    eq(env.get('review-progress').style.width, '100%');
    eq(env.get('review-progress').getAttribute('aria-valuenow'), '100');
    eq(env.get('review-progress').ariaValueText, '100%');

    const duplicate = {...VOICES[0], id: 'persona/other/regenerated', name: '  abel  ', book_id: 'Other',
        description: ' ', ref_text: ' ', audio_present: false, tags: tags('Female', ['Adult', 'Teen', 'Teen'], [])};
    const controlled = [...VOICES, duplicate];
    const helpers = env.w.CastingLibrary;
    eq(helpers.getNameKey('  ABEL   TEST '), 'abel test');
    eq(helpers.getHealthCounts(controlled, [{id: 'broken'}]), {
        missing_audio: 2, no_description: 1, duplicate_names: 2, no_sample: 2, skipped: 1});
    eq(helpers.filterVoices(controlled, {}, '', {health: 'duplicate_names'}).map(v => v.id), [VOICES[0].id, duplicate.id]);
    eq(helpers.filterVoices(controlled, {}, '', {health: 'no_description'}).map(v => v.id), [duplicate.id]);
    eq(helpers.filterVoices(controlled, {}, '', {health: 'no_sample'}).map(v => v.id), [VOICES[2].id, duplicate.id]);
    eq(helpers.filterVoices(controlled, {}, '', {health: 'missing_audio'}).map(v => v.id), [VOICES[2].id, duplicate.id]);
    eq(helpers.filterVoices(controlled, {}, '', {health: 'skipped'}), []);
    eq(helpers.filterVoices(controlled, {}, '', {variant: 'abel'}).map(v => v.id), [VOICES[0].id, duplicate.id]);
    const genderCoverage = helpers.getCoverage(controlled, 'gender');
    eq(genderCoverage.rows, [{book: 'DH', counts: [1, 1, 0, 0]}, {book: 'LOTM', counts: [0, 0, 0, 1]}, {book: 'Other', counts: [0, 1, 0, 0]}]);
    const ageCoverage = helpers.getCoverage([duplicate], 'age');
    eq(ageCoverage.rows[0].counts, [0, 1, 0, 1, 0, 0, 0]);
    eq(helpers.getCoverage([], 'gender').rows, []);

    env = setup({voices: controlled, skipped: [{id: '<script>bad()</script>', reason: '<img src=x>'}]});
    await env.w.loadCastingLibrary(); await settle();
    input(env.get('search'), 'book:dh');
    env.get('results').querySelectorAll('button').find(button => button.textContent === '2 variants').click();
    eq(cards(env).map(card => card.textContent).sort(), ['  abel  ', 'ABEL'].sort());
    env.get('clear').click(); eq(cards(env).length, 4);
    env.get('health').value = 'skipped'; env.get('health').dispatchEvent({type: 'change'});
    eq(cards(env).length, 0);
    ok(env.get('skipped').textContent.includes('<script>bad()</script>'));
    eq(env.get('skipped').querySelectorAll('script').length, 0);
    env.get('clear').click();
    input(env.get('search'), 'book:dh');
    eq(env.get('coverage').querySelectorAll('table').length, 2);
    ok(!env.get('coverage').textContent.includes('Other'));
    env.get('clear').click();
    env.get('collection').value = 'Collection';
    const memberInput = env.get('results').querySelectorAll('input').find(input => input.attrs['aria-label'] === 'Saved cast member name for ABEL');
    memberInput.value = 'Test member'; memberInput.parentElement.querySelector('button').click(); await settle();
    eq(env.calls.at(-1), ['POST', '/api/voice_library/catalog_member', {cast: 'Collection', voice_id: VOICES[0].id, name: 'Test member'}]);
    ok(env.get('results').querySelectorAll('input').find(input => input.attrs['aria-label'] === 'Saved cast member name for   abel  ').parentElement.querySelector('button').disabled);
    env.get('collection-name').value = 'New collection'; env.get('create-collection').click(); await settle();
    eq(env.get('collection').value, 'New collection');
    ok(env.calls.some(call => call[1] === '/api/voice_library/casts' && call[2].name === 'New collection'));
    env.get('collection').value = 'Collection'; env.get('match-collection').click(); await settle();
    ok(env.get('collection-review').textContent.includes('Fuzzy guess: review'));
    ok(!env.get('collection-review').textContent.includes('OTHER BOOK GENERIC'));
    env.get('collection-review').querySelector('button').click(); await settle();
    eq(env.calls.at(-1), ['POST', '/api/voice_library/apply', {cast: 'Collection', mapping: {ADAM: 'abel'}, book_token: TOKEN}]);
    ok(env.get('collection-review').textContent.includes('Applied 1 voice.'));
    eq(env.errors, []);

    env = setup({confirm: false}); await env.w.loadCastingLibrary(); await settle();
    env.get('collection').value = 'Collection'; env.get('match-collection').click(); await settle();
    env.get('collection-review').querySelector('button').click(); await settle();
    ok(!env.calls.some(call => call[1] === '/api/voice_library/apply'), 'declining a collection apply writes nothing');
    // What a cast changed must stay readable: the page keeps each note, and no toast takes its place.
    // Only when the user has left the collection, longer toasts tell it.
    for (const leaves of [false, true]) {
        const told = setup(), send = told.w.API.post;
        told.w.showToast = (...toast) => told.toasts.push(toast);
        told.w.API.post = async (url, body) => {
            if (url !== '/api/voice_library/apply') { return send(url, body); }
            if (leaves) { told.get('collection').value = ''; told.get('collection').dispatchEvent({type: 'change'}); }
            return {count: 1, warnings: ['First note.', '<b>Second</b> note.']};
        };
        await told.w.loadCastingLibrary(); await settle();
        told.get('collection').value = 'Collection'; told.get('match-collection').click(); await settle();
        told.get('collection-review').querySelector('button').click(); await settle();
        const notes = told.get('collection-review').querySelectorAll('[role="status"]');
        eq(notes.map(note => note.textContent), leaves ? [] : ['First note.', '<b>Second</b> note.']);
        eq(told.toasts, leaves ? [['First note.', 'warning', 10000], ['<b>Second</b> note.', 'warning', 10000]] : []);
    }
    // A damaged voice (#3743) is named above the table and is no option. It still hides the shared voice of the same name.
    const damaged = setup(), {get: load, post: match} = damaged.w.API;
    damaged.w.API.get = async url => url !== '/api/voice_library' ? load(url) : {
        casts: [{name: 'Collection', members: [{key: 'abel', name: 'ABEL'}, {key: 'narrator', name: 'CAST NARRATOR', type: 'damaged', damaged: true}]}],
        shared: [{key: 'narrator', name: 'SHARED NARRATOR'}, {key: 'x', name: 'SHARED X', type: 'damaged', damaged: true}, {key: 'y', name: 'SHARED Y'}]};
    damaged.w.API.post = async (url, body) => ({...await match(url, body), warnings: ['<b>These</b> voices are damaged.']});
    await damaged.w.loadCastingLibrary(); await settle();
    damaged.get('collection').value = 'Collection'; damaged.get('match-collection').click(); await settle();
    const damagedReview = damaged.get('collection-review');
    eq(damagedReview.querySelectorAll('[role="status"]').map(note => note.textContent), ['<b>These</b> voices are damaged.']);
    eq(damagedReview.querySelectorAll('option').map(option => option.textContent), ['Skip', 'SHARED Y', 'ABEL']);
    let releaseConfirm;
    env.w.showConfirm = () => new Promise(resolve => { releaseConfirm = resolve; });
    env.get('collection-review').querySelector('button').click(); await settle();
    env.get('collection').value = ''; env.get('collection').dispatchEvent({type: 'change'});
    releaseConfirm(true); await settle();
    ok(!env.calls.some(call => call[1] === '/api/voice_library/apply'), 'changing collection during confirmation invalidates the review');

    const failures = [];
    const deferredSpeakers = env => {
        const pending = [], get = env.w.API.get;
        env.w.API.get = url => url === '/api/voice_config/snapshot'
            ? new Promise((resolve, reject) => pending.push({resolve, reject})) : get(url);
        return pending;
    };
    const reply = name => ({book_token: TOKEN, voices: [{name}]});
    const check = async (name, run) => {
        try { await run(); } catch (error) { failures.push(name + ': ' + error.message); }
    };
    for (const mode of ['book success', 'book failure', 'same book success', 'same book failure']) {
        await check(mode, async () => {
            const race = setup(), pending = deferredSpeakers(race);
            race.w.currentBookFilename = 'old.json'; race.w._bookSelectionEpoch = 1;
            const old = race.w.loadCastingLibrary();
            if (mode.startsWith('book')) {
                race.w.currentBookFilename = 'new.json'; race.w._bookSelectionEpoch++;
            }
            const latest = race.w.loadCastingLibrary();
            pending[1].resolve(reply('CURRENT')); await latest;
            if (mode.endsWith('failure')) { pending[0].reject(new Error('old failed')); }
            else { pending[0].resolve(reply('OLD')); }
            await old;
            eq(race.w.CastingLibrary.state().speakers, ['CURRENT'], mode);
            const choices = race.get('results').querySelectorAll('select')
                .find(select => select.attrs['aria-label'] === 'Character to use ABEL for');
            eq(choices.querySelectorAll('option').map(option => option.value), ['', 'CURRENT']);
        });
    }
    for (const mode of ['selection', 'filename', 'reload']) {
        await check('context invalidation: ' + mode, async () => {
            const race = setup(); await race.w.loadCastingLibrary();
            race.w.currentBookFilename = 'old.json'; race.w._bookSelectionEpoch = 1;
            const pending = deferredSpeakers(race), old = race.w.loadCastingLibrary();
            if (mode === 'selection') { race.w._bookSelectionEpoch++; }
            if (mode === 'filename') { race.w.currentBookFilename = 'new.json'; }
            if (mode === 'reload') { race.w._bookSelectionEpoch++; }
            pending[0].resolve(reply('OLD')); await old;
            eq(race.w.CastingLibrary.state().speakers, ['ADAM', 'EVE']);
        });
    }
    await check('current failure clears roster', async () => {
        const race = setup(); await race.w.loadCastingLibrary();
        const pending = deferredSpeakers(race), load = race.w.loadCastingLibrary();
        pending[0].reject(new Error('current failed')); await load;
        eq(race.w.CastingLibrary.state().speakers, []);
    });
    for (const castFirst of [false, true]) {
        await check('load/cast overlap: cast first=' + castFirst, async () => {
            const race = setup(); await race.w.loadCastingLibrary();
            const pending = deferredSpeakers(race);
            const choose = () => {
                const select = race.get('results').querySelectorAll('select')
                    .find(select => select.attrs['aria-label'] === 'Character to use ABEL for');
                select.value = 'ADAM'; select.parentElement.querySelector('button').click();
            };
            let load;
            if (castFirst) { choose(); await settle(); load = race.w.loadCastingLibrary(); }
            else { load = race.w.loadCastingLibrary(); choose(); await settle(); }
            pending[1].resolve(reply('ADAM')); await settle();
            pending[0].resolve(reply(castFirst ? 'ADAM' : 'EVE')); await load; await settle();
            eq(race.w.CastingLibrary.state().speakers, ['ADAM']);
            const writes = race.calls.filter(call => call[0] === 'POST');
            eq(writes.length, castFirst ? 0 : 2, 'superseded cast preflight cannot authorize writes');
            for (const write of writes) { eq(write[2].book_token, TOKEN); }
        });
    }
    assert.deepStrictEqual(failures, []);
    console.log(JSON.stringify({passed: true, assertions}));
})().catch(error => { console.error(error); process.exit(1); });
