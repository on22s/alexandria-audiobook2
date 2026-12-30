// Run one order of clicks and replies in the cast panel, and check the Apply rules after each step.
const assert = require('node:assert/strict');
const {setup, settle} = require('./cast_panel_page.cjs');

const KINDS = {
    one: {id: 'btn-cast-apply-submit', note: 'Apply cast is still running.', reply: {count: 1}},
    many: {id: 'btn-cast-apply-bulk-submit', note: 'Apply to multiple books is still running.', reply: {results: [{name: 'Saved', count: 1}]}},
};

async function run(steps) {
    const f = setup();
    const status = f.elements['cast-status'];
    const saves = {one: null, many: null};
    const getButton = () => f.snapshot()[2];
    const getKind = button => Object.keys(KINDS).find(kind => KINDS[kind].id === button.id);

    const actions = {
        'review one': () => settle(f.matchOpenBook(), 'Hero'),
        'review many': () => settle(f.match('Saved'), 'Hero'),
        'other cast': () => f.change(f.ui._selectedCast === 'CastA' ? 'CastB' : 'CastA'),
        cancel: () => f.ui.renderCastMembers(),
        'pick books': () => f.ui.openCastApplyBulk(),
        collapse: async () => { f.card.open = false; f.card.open = true; await Promise.resolve(); },
        apply() {
            const button = getButton();
            if (!button) { return; }
            const enabled = !button.disabled, count = f.requests.length;
            const done = button.onclick();
            assert.equal(f.requests.length - count, enabled ? 1 : 0, 'Apply sends a request exactly when it is on');
            if (enabled) { saves[getKind(button)] = {done, button, request: f.requests.at(-1)}; }
        },
        'one succeeds': () => end('one', true),
        'one fails': () => end('one', false),
        'many succeeds': () => end('many', true),
        'many fails': () => end('many', false),
    };

    async function end(kind, works) {
        const save = saves[kind];
        if (!save) { return; }
        status.innerHTML = '';
        const panel = f.snapshot()[0], told = f.toasts.length, reloaded = f.reloads.length;
        if (works) { save.request.resolve(KINDS[kind].reply); } else { save.request.reject(Error('offline')); }
        await save.done;
        saves[kind] = null;
        const toasts = f.toasts.length - told;
        assert.equal(toasts + (status.innerHTML ? 1 : 0), 1, 'the end of a save is told once');
        const reloads = kind === 'one' && works ? [toasts ? 'cards' : 'all'] : [];
        assert.deepEqual(f.reloads.slice(reloaded), reloads, 'the voice cards reload exactly after a save to the open book');
        if (toasts) { assert.equal(f.snapshot()[0], panel, 'a toast leaves the panel alone'); }
    }

    for (const step of steps) {
        await actions[step]();
        const button = getButton();
        if (!button) { continue; }
        const kind = getKind(button), save = saves[kind];
        const note = save && save.button !== button ? KINDS[kind].note : '';
        assert.deepEqual(f.apply(), {disabled: !!save, note}, `after "${step}"`);
    }
}

run(JSON.parse(process.argv[3])).catch(error => { console.error(error); process.exitCode = 1; });
