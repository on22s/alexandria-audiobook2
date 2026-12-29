"""Character names are data, even when they match JavaScript object methods."""
import os
from pathlib import Path
import subprocess
import sys
import unittest


class VoiceCharacterMapTests(unittest.TestCase):
    def test_absent_and_present_names_across_load_apply_and_clear(self):
        script = r"""
const assert = require('node:assert/strict'), vm = require('node:vm');
const {runCoreScripts} = require(process.argv[1]);
const fields = new Map();
function el(id) {
    if (!fields.has(id)) {
        fields.set(id, {value: '', style: {}, dataset: {}, innerHTML: '',
            addEventListener() {}, getAttribute: () => null, setAttribute() {}, removeAttribute() {},
            classList: {toggle() {}, add() {}, remove() {}, contains: () => false}, querySelectorAll: () => []});
    }
    return fields.get(id);
}
const page = runCoreScripts(undefined, {
    document: {body: el('body'), documentElement: el('html'), addEventListener() {},
        querySelectorAll: () => [], querySelector: el, getElementById: el},
    t: (_, fallback) => fallback, CSS: {escape: String}, addEventListener() {},
    localStorage: {getItem: () => null}, MutationObserver: class { observe() {} },
    fetch: () => new Promise(() => {})
});
const api = vm.runInContext('API', page);
page.document.querySelector = () => null;
const names = ['toString', '__proto__', 'constructor', 'hasOwnProperty', 'Alice'];
const voices = names.map((name, index) => ({name, line_count: index + 1}));
const applied = [];
Object.assign(page, {
    renderVoiceDrafts() {}, refreshSingleVoiceSpeakers() {}, renderCastMembers() {},
    refreshVoiceMetadata() {}, loadVoices() {}, renderVoiceStateRows: () => 'rows',
    getVoiceListFocusSnapshot() {}, restoreVoiceListFocus() {}, showActionError(_, e) { throw e; }
});
api.get = async url => url === '/api/voice_library' ? {current_characters: voices}
    : url.endsWith('/state_timeline') ? {marker: url} : [];
api.post = async (url, body) => {
    if (url === '/api/suggest_voices') {
        return {suggestions: Object.fromEntries(names.map(name => [name, {character_style: name}]))};
    }
    assert.equal(url, '/api/suggest_voices/apply');
    applied.push([body.character, body.suggestion.character_style]);
    return {};
};
let finished = false;
process.on('beforeExit', () => assert(finished));
(async () => {
    for (const name of names) {
        await page.applyVoiceSuggestion(name);
        assert.equal(page._lineCounts[name], undefined);
    }
    assert.deepEqual(applied, []);
    await page.loadCastLibrary();
    page.applyVoiceSnapshot({voices, book_token: 'book', revision: 'one'}, 'book', {redraw: false});
    const order = [];
    const cards = ['valueOf', ...names].map(voice => ({dataset: {voice}}));
    el('voices-list').querySelectorAll = () => cards;
    el('voices-list').appendChild = card => order.push(card.dataset.voice);
    page.renderVoiceSuggestions();
    assert.deepEqual(order, [...names].reverse().concat('valueOf'));
    await page.suggestVoices(names);
    for (const {name, line_count} of voices) {
        assert.equal(page._lineCounts[name], line_count);
        assert.equal(page._voicesByName[name].name, name);
        const card = {dataset: {voice: name}, querySelector: () => el('rows')};
        const button = el('open');
        button.closest = () => card;
        await page.openVoiceStates(button);
        assert(Object.hasOwn(page._voiceStateSuggestions, name));
        assert.equal(page._voiceStateSuggestions[name].marker, '/api/voices/' + name + '/state_timeline');
        await page.applyVoiceSuggestion(name);
    }
    for (const map of [page._lineCounts, page._voicesByName, page._voiceSuggestions, page._voiceStateSuggestions]) {
        assert.equal(map.valueOf, undefined);
    }
    vm.runInContext('delete window._voiceStateSuggestions;', page);
    assert.equal(vm.runInContext('window._voiceStateSuggestions', page), undefined);
    const unsetCard = {dataset: {voice: 'toString'}, querySelector: () => el('rows'),
        querySelectorAll: () => assert.fail('Cannot apply voice rows before loading a timeline')};
    const unsetButton = el('unset-open');
    unsetButton.closest = () => unsetCard;
    await page.applyVoiceStates(unsetButton);
    await page.openVoiceStates(unsetButton);
    assert.equal(Object.getPrototypeOf(page._voiceStateSuggestions), null);
    assert.equal(page._voiceStateSuggestions.valueOf, undefined);
    assert.equal(page._voiceStateSuggestions.toString.marker, '/api/voices/toString/state_timeline');
    vm.runInContext('delete window._voiceStateSuggestions;', page);
    assert.equal(vm.runInContext('window._voiceStateSuggestions', page), undefined);
    unsetCard.dataset.voice = '__proto__';
    page.showToast = () => {};
    api.get = async () => { throw Object.assign(Error('damaged'), {
        messageKey: 'error.voice.timeline_malformed', data: {can_clear: true, timeline_revision: 'rev'}
    }); };
    await page.openVoiceStates(unsetButton);
    assert.equal(Object.getPrototypeOf(page._voiceStateSuggestions), null);
    assert.equal(page._voiceStateSuggestions.__proto__.timeline_revision, 'rev');
    assert.deepEqual(applied, names.map(name => [name, name]));
    page.clearVoiceSuggestions();
    for (const name of names) { await page.applyVoiceSuggestion(name); }
    assert.equal(applied.length, names.length);
    finished = true;
})().catch(e => {console.error(e); process.exitCode = 1;});
"""
        result = subprocess.run(
            ['node', '-e', script, str(Path(__file__).with_name('frontend_source.cjs'))],
            env={**os.environ, 'PYTHON': sys.executable}, capture_output=True, encoding='utf-8', timeout=30,
        )
        self.assertEqual(0, result.returncode, result.stdout + result.stderr)
