// Use the page fixture's actual markup and form fields on every redraw, including
// the one that might replace an edit before the autosave timer fires.
const assert = require('node:assert/strict');
const vm = require('node:vm');
const {extractSection} = require('./frontend_source.cjs');

module.exports = async function runRefresh(ctx, source, cards, renderCards, {base, scenario}) {
    const elements = {}, storage = new Map(), warnings = [], saves = [];
    const el = id => elements[id] ??= {style: {}, innerHTML: ''};
    Object.defineProperty(el('voices-list'), 'innerHTML', {set: renderCards});
    ctx.document.getElementById = el;
    el('voices-list').querySelectorAll = selector => selector === '.voice-card' ? cards : [];
    const field = (name, selector) => cards.find(c => c.dataset.voice === name).querySelector(selector);
    const request = async (url, body) => {
        const response = await fetch(base + url, body ? {
            method: 'POST', headers: {'Content-Type': 'application/json'}, body: JSON.stringify(body),
        } : {});
        const data = await response.json();
        if (!response.ok) { throw Object.assign(Error(data.detail), {status: response.status}); }
        return data;
    };
    const snapshot = '/api/voice_config/snapshot', save = '/api/voice_config/save';
    const otherTab = await request(snapshot);
    const changeCarl = () => request(save, {
        revision: otherTab.revision, book_token: otherTab.book_token,
        voices: {CARL: {alias_of: 'ANNA', ready: true, voice_presentation: 'Deep and slow'}},
    });
    let hold, snapshotRead, holdNarrator, narratorSent;
    Object.assign(ctx, {
        currentBookFilename: 'book', performance: {now: () => 0}, addEventListener() {}, setTimeout() {}, clearTimeout() {},
        localStorage: {
            get length() { return storage.size; }, key: i => [...storage.keys()][i],
            getItem: k => storage.get(k) ?? null, setItem: (k, v) => storage.set(k, v), removeItem: k => storage.delete(k),
        },
        refreshVoicesScope() {}, updateNarratorPreviewFields() {}, renderReadyCount() {}, onToggleHideReady() {},
        loadCastLibrary: async () => {}, confirmIfRemote: async () => true, voicesScopeIsNew: () => true,
        renderVoiceSuggestions() {}, showToast: msg => warnings.push(msg), getActionErrorMessage: (_, e) => e.message,
        API: {
            async get(url) {
                if (url === snapshot) {
                    const data = await request(url);
                    snapshotRead?.();
                    return data;
                }
                if (url === '/api/voice_design/list' && hold) { return hold; }
                return url === '/api/lora/models' ? [{id: 'alto', name: 'Alto'}] : [];
            },
            async post(url, body) {
                if (url === '/api/suggest_voices') {
                    if (scenario === 'two tabs') { await changeCarl(); }
                    return {suggestions: {ANNA: {adapter_id: 'alto'}}};
                }
                if (url === '/api/narrator/strategy' && holdNarrator) {
                    narratorSent();
                    await holdNarrator;
                }
                if (url === save) { saves.push(body); }
                return request(url, body);
            },
        },
    });
    vm.runInContext('let _voiceSaveSnapshot = null;', ctx);
    for (const [first, last] of [
        ['function createSerializedSaveQueue(', 'function reportBrowserFailure('],
        ['async function refreshVoiceMetadata()', 'window.selectVoiceVersion ='],
        ['let _voiceStatusClearTimer =', '// Auto-save on any change inside the voices list'],
        ['async function suggestVoices(', 'window.suggestMoreVoices ='],
    ]) {
        vm.runInContext(extractSection(source, first, last), ctx);
    }
    if (scenario.startsWith('narrator ')) {
        vm.runInContext(extractSection(source, 'function showActionError(', 'function getActionErrorMessage('), ctx);
        vm.runInContext(extractSection(source, 'window.saveNarratorStrategy =', 'window.previewNarratorSelection ='), ctx);
    }
    await ctx.loadVoices();
    const style = () => field('ANNA', '.character-style');
    const edit = () => { style().value = 'Bright'; ctx.saveVoicesDebounced(); };
    let saveError;
    if (scenario === 'design during suggest') {
        const designLine = () => field('ANNA', '.design-line-select');
        const designCount = () => field('ANNA', '.design-count');
        designLine().value = 'Bring the second lantern before the wind rises.';
        designLine().dataset.loaded = '1';
        designLine().options.push({value: designLine().value});
        designCount().value = '4';
        ctx.saveVoicesDebounced();
        await ctx.flushVoiceSaves();
        await ctx.suggestVoices();
        assert.match(el('suggest-status').innerHTML, /Suggested 1 voice/);
        assert.equal(designLine().value, 'Bring the second lantern before the wind rises.');
        assert.equal(designLine().dataset.loaded, '1');
        assert.equal(designLine().options.length, 2);
        assert.equal(designCount().value, '4');
        edit();
    } else if (scenario.startsWith('narrator ')) {
        let releaseNarrator;
        holdNarrator = new Promise(resolve => { releaseNarrator = resolve; });
        const sent = new Promise(resolve => { narratorSent = resolve; });
        const select = el('narrator-strategy');
        select.value = 'character';
        const saving = ctx.saveNarratorStrategy('character');
        await sent;
        try { await ctx.suggestVoices(); } finally { releaseNarrator(); }
        const strategyWhileSaving = select.value;
        await saving;
        assert.match(el('suggest-status').innerHTML, /Suggested 1 voice/);
        if (scenario === 'narrator refused during suggest') {
            assert.equal(select.value, 'global', 'A rejected strategy must stop driving the narrator preview');
            assert.equal(el('narrator-focus-group').style.display, 'none');
            assert.match(warnings.splice(0).join(' '), /Book state busy/);
        } else {
            assert.equal(select.value, 'character');
            assert.deepEqual(warnings.splice(0), ['Narrator strategy saved.']);
        }
        assert.equal(strategyWhileSaving, 'character');
        await ctx.refreshVoiceMetadata();
        edit();
    } else if (scenario === 'two tabs' || scenario === 'one tab') {
        await ctx.suggestVoices();
        assert.match(el('suggest-status').innerHTML, /Suggested 1 voice/);
        edit();
    } else if (scenario === 'metadata') {
        await changeCarl();
        await ctx.refreshVoiceMetadata();
        edit();
    } else if (scenario === 'failed redraw') {
        await changeCarl();
        ctx.getStateVoiceCardsMarkup = () => { throw Error('render failed'); };
        await assert.rejects(ctx.refreshVoiceMetadata(), /render failed/);
        edit();
    } else if (scenario === 'restored revision') {
        field('CARL', '.voice-ready').checked = true;
        ctx.saveVoicesDebounced();
        await ctx.flushVoiceSaves();
        const latest = await request(snapshot);
        assert.notEqual(latest.revision, otherTab.revision);
        const restored = await request(save, {
            revision: latest.revision, book_token: latest.book_token, voices: {CARL: {ready: false}},
        });
        assert.equal(restored.revision, otherTab.revision);
        await ctx.loadVoices(false);
        edit();
    } else {
        if (scenario === 'conflict') { await changeCarl(); }
        let release;
        hold = new Promise(resolve => { release = resolve; });
        const read = new Promise(resolve => { snapshotRead = resolve; });
        const loading = ctx.loadVoices().catch(error => { assert.equal(error.voiceLoadObsolete, true, error.message); });
        await read;
        await new Promise(setImmediate); // snapshot processed, one catalog still outstanding
        edit();
        if (scenario === 'saved edit') { await ctx.flushVoiceSaves(); }
        release([]);
        await loading;
    }
    try { await ctx.flushVoiceSaves(); } catch (error) {
        assert.equal(error.status, 409, error.message);
        saveError = error.status;
    }
    const twoSaves = ['restored revision', 'design during suggest'].includes(scenario);
    assert.equal(saves.length, twoSaves ? 2 : 1);
    assert.deepEqual(warnings, []);
    const draft = [...storage.keys()].find(k => k.startsWith('alexandria.voice-draft.'));
    return {style: style().value, alias: field('CARL', '.alias-select').value, saveError,
        draft: draft && JSON.parse(storage.get(draft)).voices.ANNA.character_style,
        status: el('voice-save-status').innerHTML};
};
