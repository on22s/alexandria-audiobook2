"""Node-driven regression tests for #4136 in app/static/js/app-casting.js.

Covers review-modal shortcut guards, single-flight status advancement and
recovery, non-research saveMark per-voice sequence and reload-epoch ordering,
and sibling loadCollections request ordering against the real production scripts.
"""
from pathlib import Path
import json
import subprocess
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[2]

HARNESS_PREAMBLE = r'''
const fs = require('fs');
const path = require('path');
const assert = require('node:assert/strict');

const root = process.argv[2];
const existing = fs.readFileSync(path.join(root, 'app/tests/speaker_review_ui_fixture.js'), 'utf8');
const stop = existing.indexOf('\nconst root=process.argv[2]');
assert(stop > 0, 'speaker_review_ui_fixture.js marker missing');
const {makeWindow, Element} = new Function('require', existing.slice(0, stop) + '\nreturn {makeWindow, Element};')(require);

const html = fs.readFileSync(path.join(root, 'app/static/index.html'), 'utf8');
const start = html.indexOf('<div id="casting-tab"');
const end = html.indexOf('<!-- Preparer Tab -->', start);
assert(start > 0 && end > start, 'casting-tab markup missing');

const coreSource = require(path.join(root, 'app/tests/frontend_source.cjs')).readCoreSource(path.join(root, 'app/static'));
const progressStart = coreSource.indexOf('// --- Textured progress bars (#2042) ---');
const progressEnd = coreSource.indexOf('// --- End textured progress bars ---');
assert(progressStart > 0 && progressEnd > progressStart, 'textured progress component missing');
const progressSource = coreSource.slice(progressStart, progressEnd);

const i18nSource = fs.readFileSync(path.join(root, 'app/static/js/app-i18n.js'), 'utf8');
const labelsSource = fs.readFileSync(path.join(root, 'app/static/js/app-casting-labels.js'), 'utf8');
const researchSource = fs.readFileSync(path.join(root, 'app/static/js/app-casting-research.js'), 'utf8');
const castingSource = fs.readFileSync(path.join(root, 'app/static/js/app-casting.js'), 'utf8');

const settle = async () => {
    for (let i = 0; i < 8; i++) {
        await new Promise(resolve => setImmediate(resolve));
    }
};

const makeVoices = () => [
    {id: 'v0', source: 'persona', book_id: 'B1', name: 'ALPHA', description: 'Voice zero.',
     ref_text: 'Zero.', preview_url: '/designed_voices/v0.wav', audio_present: true,
     tags: {gender: 'Male', ages: ['Adult'], tones: ['calm'], textures: []}},
    {id: 'v1', source: 'persona', book_id: 'B1', name: 'BETA', description: 'Voice one.',
     ref_text: 'One.', preview_url: '/designed_voices/v1.wav', audio_present: true,
     tags: {gender: 'Female', ages: ['Adult'], tones: ['warm'], textures: []}},
    {id: 'v2', source: 'persona', book_id: 'B1', name: 'CHARLIE', description: 'Voice two.',
     ref_text: 'Two.', preview_url: '/designed_voices/v2.wav', audio_present: true,
     tags: {gender: 'Male', ages: ['Young Adult'], tones: ['bright'], textures: []}},
    {id: 'v3', source: 'persona', book_id: 'B1', name: 'DELTA', description: 'Voice three.',
     ref_text: 'Three.', preview_url: '/designed_voices/v3.wav', audio_present: true,
     tags: {gender: 'Female', ages: ['Older / Elderly'], tones: ['steady'], textures: []}},
];

function setup({withResearch = false, voices = null, initialMarks = null} = {}) {
    const w = makeWindow(html.slice(start, end));
    const voiceList = voices || makeVoices();
    const serverMarks = initialMarks ? JSON.parse(JSON.stringify(initialMarks)) : {};
    const calls = [], errors = [], toasts = [];
    const env = {
        w, calls, errors, toasts, serverMarks,
        deferMarks: false, pendingMarks: [],
        deferLibrary: false, pendingLibrary: [],
        deferBatch: false, pendingBatch: [],
        collections: [{name: 'Initial', members: []}],
        get: id => w.document.getElementById('casting-' + id),
    };
    w.API = {
        get: async url => {
            calls.push(['GET', url]);
            if (url === '/api/casting/voices') {
                return {voices: JSON.parse(JSON.stringify(voiceList)),
                        marks: JSON.parse(JSON.stringify(serverMarks)), skipped: [], activity: []};
            }
            if (url === '/api/voice_config/snapshot') {
                return {book_token: 't'.repeat(64), voices: [{name: 'HERO'}]};
            }
            if (url === '/api/voice_library') {
                if (env.deferLibrary) {
                    return new Promise((resolve, reject) => env.pendingLibrary.push({resolve, reject}));
                }
                return {casts: JSON.parse(JSON.stringify(env.collections)), shared: []};
            }
            throw new Error('unexpected GET ' + url);
        },
        post: async (url, body) => {
            calls.push(['POST', url, JSON.parse(JSON.stringify(body))]);
            if (url === '/api/casting/marks') {
                if (env.deferMarks) {
                    return new Promise((resolve, reject) => env.pendingMarks.push({body, resolve, reject}));
                }
                const {voice_id, expected_lifecycle, ...patch} = body;
                const merged = {...(serverMarks[voice_id] || {}), ...patch};
                serverMarks[voice_id] = merged;
                return {voice_id, mark: JSON.parse(JSON.stringify(merged))};
            }
            if (url === '/api/casting/marks/batch') {
                if (env.deferBatch) {
                    return new Promise((resolve, reject) => env.pendingBatch.push({body, resolve, reject}));
                }
                const updated = {};
                for (const change of body.changes || []) {
                    const merged = {...(serverMarks[change.voice_id] || {}), ...change.patch};
                    serverMarks[change.voice_id] = merged;
                    updated[change.voice_id] = JSON.parse(JSON.stringify(merged));
                }
                return {marks: updated, activity: []};
            }
            if (url === '/api/voice_library/casts') {
                env.collections.push({name: body.name, members: []});
                return {status: 'created'};
            }
            return {status: 'ok'};
        },
    };
    w.showToast = (message, type) => toasts.push([type, String(message)]);
    w.showActionError = (action, error) => errors.push([String(action), String(error?.message || error)]);
    w.showConfirm = async () => true;
    w.stopDesignedVoicePlayback = () => {};
    w.Audio = class {
        constructor(src) { this.src = src; w.played.push(src); }
        play() { return Promise.resolve(); }
        pause() {}
        addEventListener() {}
    };
    w.played = [];
    w.eval(i18nSource);
    w.eval(labelsSource);
    w.eval(progressSource);
    if (withResearch) {
        w.eval(researchSource);
    }
    w.eval(castingSource);
    return env;
}

function sendKey(env, eventInit) {
    let prevented = false;
    const event = {
        type: 'keydown',
        target: env.get('review-modal'),
        preventDefault() { prevented = true; },
        ...eventInit,
    };
    env.w.CastingLibrary.onReviewKey(event);
    return prevented;
}
'''


def _run_node(body: str) -> dict:
    script = (
        HARNESS_PREAMBLE
        + "\n(async () => {\n"
        + body
        + "\nconsole.log(JSON.stringify({passed: true}));\n"
        + "})().catch(error => { console.error(error); process.exit(1); });\n"
    )
    with tempfile.NamedTemporaryFile('w', suffix='.js', delete=False, encoding='utf-8') as handle:
        handle.write(script)
        script_path = Path(handle.name)
    try:
        result = subprocess.run(
            ['node', str(script_path), str(ROOT)],
            capture_output=True,
            text=True,
            encoding='utf-8',
            timeout=30,
        )
    finally:
        script_path.unlink(missing_ok=True)
    if result.returncode != 0:
        raise AssertionError(result.stdout + result.stderr)
    return json.loads(result.stdout.strip().splitlines()[-1])


class CastingReviewModalJsTests(unittest.TestCase):
    def test_on_review_key_ignores_modifiers_ime_repeat_and_prototype_keys(self):
        receipt = _run_node(r'''
const env = setup();
await env.w.loadCastingLibrary();
await settle();
env.get('review').click();
await settle();
assert.equal(env.w.CastingLibrary.state().review.index, 0);

env.calls.length = 0;
const playedStart = env.w.played.length;

// Ctrl, Meta (Cmd), and Alt modifier shortcuts must never be hijacked.
for (const mod of ['ctrlKey', 'metaKey', 'altKey']) {
    for (const key of ['r', 'c', 's', 'R', 'C', 'S', 'ArrowRight', 'ArrowLeft', ' ']) {
        const prevented = sendKey(env, {key, [mod]: true});
        assert.equal(prevented, false, `${mod}+${key} must not call preventDefault`);
    }
}
await settle();
assert.equal(env.calls.length, 0, 'modifier shortcuts must not post marks');
assert.equal(env.w.CastingLibrary.state().review.index, 0, 'modifier shortcuts must not navigate');
assert.equal(env.w.played.length, playedStart, 'modifier+Space must not play audio');

// Already-handled events and active IME composition must return early.
for (const extra of [{defaultPrevented: true}, {isComposing: true}, {keyCode: 229}]) {
    for (const key of ['s', 'ArrowRight', ' ']) {
        const prevented = sendKey(env, {key, ...extra});
        assert.equal(prevented, false, `event with ${JSON.stringify(extra)} must be ignored`);
    }
}
await settle();
assert.equal(env.calls.length, 0);
assert.equal(env.w.CastingLibrary.state().review.index, 0);
assert.equal(env.w.played.length, playedStart);

// Auto-repeat must not spam status marks or strobe playback; Shift+Arrow / Shift+Space stay native.
for (const key of ['s', 'c', 'r', ' ']) {
    assert.equal(sendKey(env, {key, repeat: true}), false, `repeat ${key} must be ignored`);
}
for (const key of ['ArrowRight', 'ArrowLeft', ' ']) {
    assert.equal(sendKey(env, {key, shiftKey: true}), false, `Shift+${key} must not be intercepted`);
}
await settle();
assert.equal(env.calls.length, 0);
assert.equal(env.w.CastingLibrary.state().review.index, 0);
assert.equal(env.w.played.length, playedStart);

// Prototype property names and Escape must pass through untouched.
for (const key of ['Escape', 'toString', 'constructor', 'valueOf', '__proto__']) {
    assert.equal(sendKey(env, {key}), false, `${key} must not be intercepted`);
}
// Null/missing event must return cleanly without throwing.
env.w.CastingLibrary.onReviewKey(null);
await settle();
assert.equal(env.calls.length, 0);

// Legitimate single-key shortcuts still work, including uppercase S / Shift+S.
assert.equal(sendKey(env, {key: 'S', shiftKey: true}), true);
await settle();
assert.equal(env.calls.filter(c => c[0] === 'POST').length, 1);
assert.equal(env.w.CastingLibrary.state().marks.v0.status, 'shortlist');
assert.equal(env.w.CastingLibrary.state().review.index, 1);

assert.equal(sendKey(env, {key: 'ArrowLeft'}), true);
assert.equal(env.w.CastingLibrary.state().review.index, 0);
assert.equal(sendKey(env, {key: 'ArrowRight'}), true);
assert.equal(env.w.CastingLibrary.state().review.index, 1);
assert.equal(sendKey(env, {key: ' '}), true);
assert.equal(env.w.played.length, playedStart + 1);
''')
        self.assertTrue(receipt['passed'])

    def test_on_review_key_ignores_editable_targets_and_preserves_control_behavior(self):
        receipt = _run_node(r'''
const env = setup();
await env.w.loadCastingLibrary();
await settle();
env.get('review').click();
await settle();
env.calls.length = 0;
const playedStart = env.w.played.length;

// Build nested DOM elements using the fixture's Element class.
const doc = env.w.document;
const selectEl = doc.createElement('select');
const optionEl = doc.createElement('option');
selectEl.append(optionEl);

const editableDiv = doc.createElement('div');
editableDiv.setAttribute('contenteditable', 'true');
const nestedInEditable = doc.createElement('span');
editableDiv.append(nestedInEditable);

const editableEmpty = doc.createElement('div');
editableEmpty.setAttribute('contenteditable', '');

const editablePlaintext = doc.createElement('div');
editablePlaintext.setAttribute('contenteditable', 'plaintext-only');

const editablePropOnly = doc.createElement('div');
editablePropOnly.contentEditable = 'true';

const roleTextbox = doc.createElement('div');
roleTextbox.setAttribute('role', 'textbox');
const nestedInTextbox = doc.createElement('span');
roleTextbox.append(nestedInTextbox);

const closestOnlyMock = {
    tagName: 'SPAN',
    closest: sel => sel.includes('input') ? {tagName: 'INPUT'} : null,
};
const closestEditableMock = {
    tagName: 'SPAN',
    closest: sel => sel.includes('contenteditable') ? {tagName: 'DIV'} : null,
};

const editableTargets = [
    ['INPUT', {tagName: 'INPUT'}],
    ['SELECT', {tagName: 'SELECT'}],
    ['TEXTAREA', {tagName: 'TEXTAREA'}],
    ['option inside select', optionEl],
    ['contenteditable=true', editableDiv],
    ['child inside contenteditable=true', nestedInEditable],
    ['text node inside contenteditable=true', {nodeType: 3, parentNode: editableDiv}],
    ['contenteditable empty attr', editableEmpty],
    ['contenteditable=plaintext-only', editablePlaintext],
    ['contentEditable property', editablePropOnly],
    ['isContentEditable true', {tagName: 'DIV', isContentEditable: true}],
    ['child inside role=textbox', nestedInTextbox],
    ['role=combobox', {tagName: 'DIV', role: 'combobox'}],
    ['role=searchbox', {tagName: 'DIV', role: 'searchbox'}],
    ['role=spinbutton', {tagName: 'DIV', role: 'spinbutton'}],
    ['contentEditable inherit with attr true', {tagName: 'DIV', contentEditable: 'inherit', getAttribute: n => n === 'contenteditable' ? 'true' : null}],
    ['closest input mock', closestOnlyMock],
    ['closest contenteditable mock', closestEditableMock],
];

for (const [label, target] of editableTargets) {
    for (const key of ['s', 'c', 'r', 'ArrowRight', 'ArrowLeft', ' ', 'Escape']) {
        const prevented = sendKey(env, {key, target});
        assert.equal(prevented, false, `${key} on ${label} must not be intercepted`);
    }
}
await settle();
assert.equal(env.calls.length, 0);
assert.equal(env.w.CastingLibrary.state().review.index, 0);
assert.equal(env.w.played.length, playedStart);

// Non-editable island inside contenteditable="true" still allows modal shortcuts.
const nonEditableIsland = doc.createElement('span');
nonEditableIsland.setAttribute('contenteditable', 'false');
editableDiv.append(nonEditableIsland);
assert.equal(sendKey(env, {key: 'ArrowRight', target: nonEditableIsland}), true);
assert.equal(env.w.CastingLibrary.state().review.index, 1);

const explicitFalseMock = {tagName: 'SPAN', isContentEditable: false, parentElement: {tagName: 'DIV', isContentEditable: true}};
assert.equal(sendKey(env, {key: 'ArrowLeft', target: explicitFalseMock}), true);
assert.equal(env.w.CastingLibrary.state().review.index, 0);

// Interactive controls keep native Space (#1806), including nested icons inside buttons,
// while status/arrow shortcuts still work when a modal button has focus.
const btn = doc.createElement('button');
const icon = doc.createElement('i');
btn.append(icon);
for (const target of [btn, icon, {tagName: 'A'}, {tagName: 'SUMMARY'}, {tagName: 'AUDIO'}, {tagName: 'DIV', role: 'button'}, {tagName: 'DIV', role: 'slider'}]) {
    assert.equal(sendKey(env, {key: ' ', target}), false, 'Space on interactive control must not be intercepted');
}
assert.equal(env.w.played.length, playedStart);

// Slider / audio targets keep native arrow keys, while a focused button still navigates and marks.
assert.equal(sendKey(env, {key: 'ArrowRight', target: {tagName: 'DIV', role: 'slider'}}), false);
assert.equal(sendKey(env, {key: 'ArrowRight', target: {tagName: 'AUDIO'}}), false);
assert.equal(env.w.CastingLibrary.state().review.index, 0);
assert.equal(sendKey(env, {key: 'ArrowRight', target: btn}), true);
assert.equal(env.w.CastingLibrary.state().review.index, 1);
assert.equal(sendKey(env, {key: 's', target: btn}), true);
await settle();
assert.equal(env.w.CastingLibrary.state().marks.v1.status, 'shortlist');
assert.equal(env.w.CastingLibrary.state().review.index, 2);
''')
        self.assertTrue(receipt['passed'])

    def test_review_status_prevents_double_advance_and_recovers_on_error_nav_close_reload(self):
        receipt = _run_node(r'''
// 1) Non-research mode: rapid double-press and button double-click never skip a voice.
let env = setup();
await env.w.loadCastingLibrary();
await settle();
env.get('review').click();
await settle();
env.deferMarks = true;
env.calls.length = 0;

sendKey(env, {key: 's'});
sendKey(env, {key: 's'});
env.get('review-reject').click();
await settle();
assert.equal(env.pendingMarks.length, 1, 'overlapping reviewStatus calls must dispatch only one POST');
assert.equal(env.pendingMarks[0].body.voice_id, 'v0');
assert.equal(env.pendingMarks[0].body.status, 'shortlist');

env.pendingMarks.shift().resolve({voice_id: 'v0', mark: {status: 'shortlist'}});
await settle();
assert.equal(env.w.CastingLibrary.state().review.index, 1, 'must advance once from 0 to 1, never skipping v1');

// 2) Failed POST does not advance AND unlocks modal for immediate retry.
sendKey(env, {key: 'c'});
await settle();
assert.equal(env.pendingMarks.length, 1);
env.pendingMarks.shift().reject(new Error('network down'));
await settle();
assert.equal(env.w.CastingLibrary.state().review.index, 1, 'failed save must not advance');
assert.equal(env.errors.length, 1);

// Retry on v1 after error succeeds and advances to v2.
sendKey(env, {key: 'c'});
await settle();
assert.equal(env.pendingMarks.length, 1);
env.pendingMarks.shift().resolve({voice_id: 'v1', mark: {status: 'callback'}});
await settle();
assert.equal(env.w.CastingLibrary.state().review.index, 2, 'retry after error must succeed and advance');

// 3) Malformed responses ({}, null, array, Date, RegExp, Map, Math, class instance) fail cleanly
// without advancing, corrupting marks, wiping unsaved notes, or locking the modal.
env.get('review-notes').value = 'Keep this draft';
for (const badReply of [{}, {voice_id: 'v2', mark: null}, {voice_id: 'v2', mark: ['bad']},
    {voice_id: 'v2', mark: new Date()}, {voice_id: 'v2', mark: /bad/},
    {voice_id: 'v2', mark: new Map()}, {voice_id: 'v2', mark: env.w.eval('Math')},
    {voice_id: 'v2', mark: env.w.eval('({[Symbol.iterator]: function* () {}})')},
    {voice_id: 'v2', mark: new (class CustomMark { constructor() { this.status = 'reject'; } })()}]) {
    sendKey(env, {key: 'r'});
    await settle();
    env.pendingMarks.shift().resolve(badReply);
    await settle();
    assert.equal(env.w.CastingLibrary.state().review.index, 2, 'malformed response must not advance');
    assert.equal(env.w.CastingLibrary.state().marks.v2, undefined, 'malformed response must not corrupt marks');
    assert.equal(env.get('review-notes').value, 'Keep this draft', 'failed save must not wipe unsaved review notes');
}
// Failed review-save-notes and failed background card save both keep unsaved draft intact.
env.get('review-save-notes').click();
await settle();
env.pendingMarks.shift().reject(new Error('notes timeout'));
await settle();
assert.equal(env.get('review-notes').value, 'Keep this draft', 'failed Save notes must not wipe draft text');
const bgSelect = env.get('results').querySelectorAll('select')
    .find(sel => sel.attrs['aria-label'] === 'Review status for ALPHA');
bgSelect.value = 'reject';
bgSelect.dispatchEvent({type: 'change'});
await settle();
env.pendingMarks.shift().reject(new Error('background card save failed'));
await settle();
assert.equal(env.get('review-notes').value, 'Keep this draft', 'failed background card save must not wipe review draft');
// Null-prototype plain mark object is accepted.
sendKey(env, {key: 'r'});
await settle();
env.pendingMarks.shift().resolve({voice_id: 'v2', mark: Object.assign(Object.create(null), {status: 'callback'})});
await settle();
assert.equal(env.w.CastingLibrary.state().marks.v2.status, 'callback');
assert.equal(env.w.CastingLibrary.state().review.index, 3);
sendKey(env, {key: 'ArrowLeft'});
assert.equal(env.w.CastingLibrary.state().review.index, 2);
delete env.w.CastingLibrary.state().marks.v2;

// 4) Manual navigation while save is in flight prevents stale auto-advance.
sendKey(env, {key: 'r'});
await settle();
sendKey(env, {key: 'ArrowRight'});
assert.equal(env.w.CastingLibrary.state().review.index, 3);
env.pendingMarks.shift().resolve({voice_id: 'v2', mark: {status: 'reject'}});
await settle();
assert.equal(env.w.CastingLibrary.state().marks.v2.status, 'reject');
assert.equal(env.w.CastingLibrary.state().review.index, 3);

// Also test round-trip ArrowLeft -> ArrowRight while save is in flight at index 1.
sendKey(env, {key: 'ArrowLeft'});
sendKey(env, {key: 'ArrowLeft'});
assert.equal(env.w.CastingLibrary.state().review.index, 1);
sendKey(env, {key: 's'});
await settle();
sendKey(env, {key: 'ArrowRight'});
sendKey(env, {key: 'ArrowLeft'});
assert.equal(env.w.CastingLibrary.state().review.index, 1);
env.pendingMarks.shift().resolve({voice_id: 'v1', mark: {status: 'shortlist'}});
await settle();
assert.equal(env.w.CastingLibrary.state().review.index, 1, 'round-trip manual navigation cancels stale auto-advance');

// 5) Boundary no-op ArrowLeft at index 0 does not cancel auto-advance.
sendKey(env, {key: 'ArrowLeft'});
assert.equal(env.w.CastingLibrary.state().review.index, 0);
sendKey(env, {key: 'c'});
await settle();
sendKey(env, {key: 'ArrowLeft'});
env.pendingMarks.shift().resolve({voice_id: 'v0', mark: {status: 'callback'}});
await settle();
assert.equal(env.w.CastingLibrary.state().review.index, 1, 'clamped no-op move at index 0 still advances');

// 6) Close and reopen modal during in-flight save on a fresh list (index 0, not end of list):
// new session is unlocked and ignores old advance.
env = setup();
await env.w.loadCastingLibrary();
await settle();
env.get('review').click();
await settle();
env.deferMarks = true;
assert.equal(env.w.CastingLibrary.state().review.index, 0);
sendKey(env, {key: 'r'});
await settle();
const oldReq = env.pendingMarks.shift();
env.get('review-modal').dispatchEvent({type: 'hidden.bs.modal'});
assert.equal(env.w.CastingLibrary.state().review, null);

env.get('review').click();
await settle();
const reopenedIndex = env.w.CastingLibrary.state().review.index;
assert.equal(reopenedIndex, 0, 'reopened modal starts at index 0 before end of list');
// Resolving the old request (for v0) must not advance the newly opened modal.
oldReq.resolve({voice_id: 'v0', mark: {status: 'reject'}});
await settle();
assert.equal(env.w.CastingLibrary.state().review.index, 0, 'late close-era reply must not advance reopened modal');

// And the reopened modal must NOT be locked.
sendKey(env, {key: 's'});
await settle();
assert.equal(env.pendingMarks.length, 1, 'reopened modal accepts status marks immediately');
env.pendingMarks.shift().resolve({voice_id: 'v0', mark: {status: 'shortlist'}});
await settle();
assert.equal(env.w.CastingLibrary.state().review.index, 1, 'reopened modal advances normally on its own save');

// 7) loadCastingLibrary() during in-flight reviewStatus unlocks modal and ignores stale reply.
env = setup();
await env.w.loadCastingLibrary();
await settle();
env.get('review').click();
await settle();
env.deferMarks = true;
sendKey(env, {key: 's'});
await settle();
const staleBeforeReload = env.pendingMarks.shift();
await env.w.loadCastingLibrary();
await settle();
// Modal can immediately mark after reload even before old request settles.
sendKey(env, {key: 'c'});
await settle();
assert.equal(env.pendingMarks.length, 1, 'reload clears stale review in-flight lock');
const freshAfterReload = env.pendingMarks.shift();
staleBeforeReload.resolve({voice_id: 'v0', mark: {status: 'shortlist'}});
await settle();
assert.equal(env.w.CastingLibrary.state().marks.v0, undefined, 'old-epoch reply must not overwrite reloaded marks');
assert.equal(env.w.CastingLibrary.state().review.index, 0, 'old-epoch reply must not advance after reload');
// Stale finish must NOT clear the active post-reload save lock.
sendKey(env, {key: 'r'});
await settle();
assert.equal(env.pendingMarks.length, 0, 'stale finish must not unlock modal while fresh save is in flight');
freshAfterReload.resolve({voice_id: 'v0', mark: {status: 'callback'}});
await settle();
assert.equal(env.w.CastingLibrary.state().marks.v0.status, 'callback');
assert.equal(env.w.CastingLibrary.state().review.index, 1);

// Unknown status badge and missing voice slot behave cleanly.
env.w.CastingLibrary.state().marks.v0 = {status: 'future_status', notes: ''};
env.w.CastingLibrary.state().marks.v1 = {status: 'shortlist', notes: ''};
env.w.CastingLibrary.state().marks.v2 = {status: 'callback', notes: ''};
env.w.CastingLibrary.state().marks.v3 = {status: 'reject', notes: ''};
env.get('review').click();
await settle();
const badHead = env.get('review-body').children[0];
assert.equal(badHead.children[1].textContent, 'Unknown status');
env.w.CastingLibrary.state().review.list[env.w.CastingLibrary.state().review.index] = null;
const callsBeforeNull = env.calls.length;
sendKey(env, {key: 's'});
await settle();
assert.equal(env.calls.length, callsBeforeNull, 'missing voice must not dispatch saveMark');

// 8) Research mode: rapid double-press sends only one batch POST and advances once.
env = setup({withResearch: true});
await env.w.loadCastingLibrary();
await settle();
env.get('review').click();
await settle();
env.deferBatch = true;
sendKey(env, {key: 's'});
sendKey(env, {key: 'r'});
await settle();
assert.equal(env.pendingBatch.length, 1, 'research mode reviewStatus must also deduplicate rapid presses');
assert.equal(env.pendingBatch[0].body.changes[0].patch.status, 'shortlist');
env.pendingBatch.shift().resolve({marks: {v0: {status: 'shortlist'}}, activity: []});
await settle();
assert.equal(env.w.CastingLibrary.state().review.index, 1);
''')
        self.assertTrue(receipt['passed'])

    def test_non_research_save_mark_enforces_per_voice_sequence_and_reload_epoch(self):
        receipt = _run_node(r'''
let env = setup();
await env.w.loadCastingLibrary();
await settle();
env.deferMarks = true;

// Out-of-order responses for the same voice: newer reject resolves before older shortlist.
const statusSelect = env.get('results').querySelectorAll('select')
    .find(sel => sel.attrs['aria-label'] === 'Review status for ALPHA');
assert.ok(statusSelect, 'ALPHA status select missing');
statusSelect.value = 'shortlist';
statusSelect.dispatchEvent({type: 'change'});
statusSelect.value = 'reject';
statusSelect.dispatchEvent({type: 'change'});
await settle();
assert.equal(env.pendingMarks.length, 2);

const reqShortlist = env.pendingMarks.shift();
const reqReject = env.pendingMarks.shift();
reqReject.resolve({voice_id: 'v0', mark: {status: 'reject'}});
await settle();
assert.equal(env.w.CastingLibrary.state().marks.v0.status, 'reject');

// Late older response must NOT overwrite newer mark.
reqShortlist.resolve({voice_id: 'v0', mark: {status: 'shortlist'}});
await settle();
assert.equal(env.w.CastingLibrary.state().marks.v0.status, 'reject', 'stale older response must not overwrite newer mark');

// Stale older rejection must NOT show a misleading error or clobber newer mark.
const statusSelect2 = env.get('results').querySelectorAll('select')
    .find(sel => sel.attrs['aria-label'] === 'Review status for ALPHA');
statusSelect2.value = 'callback';
statusSelect2.dispatchEvent({type: 'change'});
statusSelect2.value = 'shortlist';
statusSelect2.dispatchEvent({type: 'change'});
await settle();
const staleFailReq = env.pendingMarks.shift();
const newerOkReq = env.pendingMarks.shift();
newerOkReq.resolve({voice_id: 'v0', mark: {status: 'shortlist'}});
await settle();
staleFailReq.reject(new Error('late timeout'));
await settle();
assert.equal(env.errors.length, 0, 'stale failure must not surface error');
assert.equal(env.w.CastingLibrary.state().marks.v0.status, 'shortlist');

// Review modal Save notes out-of-order: older note response must not overwrite newer note.
env.get('review').click();
await settle();
env.get('review-notes').value = 'Older draft';
env.get('review-save-notes').click();
env.get('review-notes').value = 'Final note';
env.get('review-save-notes').click();
await settle();
assert.equal(env.pendingMarks.length, 2);
const noteOld = env.pendingMarks.shift();
const noteNew = env.pendingMarks.shift();
const noteVoiceId = noteNew.body.voice_id;
noteNew.resolve({voice_id: noteVoiceId, mark: {status: 'unreviewed', notes: 'Final note'}});
await settle();
assert.equal(env.w.CastingLibrary.state().marks[noteVoiceId].notes, 'Final note');
assert.equal(env.get('review-notes').value, 'Final note');
noteOld.resolve({voice_id: noteVoiceId, mark: {status: 'unreviewed', notes: 'Older draft'}});
await settle();
assert.equal(env.w.CastingLibrary.state().marks[noteVoiceId].notes, 'Final note');
assert.equal(env.get('review-notes').value, 'Final note');

// Concurrent saves on DIFFERENT voices both commit independently regardless of response order.
const alphaSel = env.get('results').querySelectorAll('select')
    .find(sel => sel.attrs['aria-label'] === 'Review status for ALPHA');
const betaSel = env.get('results').querySelectorAll('select')
    .find(sel => sel.attrs['aria-label'] === 'Review status for BETA');
alphaSel.value = 'callback';
alphaSel.dispatchEvent({type: 'change'});
betaSel.value = 'reject';
betaSel.dispatchEvent({type: 'change'});
await settle();
const reqAlpha = env.pendingMarks.shift();
const reqBeta = env.pendingMarks.shift();
reqBeta.resolve({voice_id: 'v1', mark: {status: 'reject'}});
await settle();
reqAlpha.resolve({voice_id: 'v0', mark: {status: 'callback'}});
await settle();
assert.equal(env.w.CastingLibrary.state().marks.v0.status, 'callback');
assert.equal(env.w.CastingLibrary.state().marks.v1.status, 'reject');

// Reload epoch invalidates in-flight saveMark success and failure.
const charlieSel = env.get('results').querySelectorAll('select')
    .find(sel => sel.attrs['aria-label'] === 'Review status for CHARLIE');
charlieSel.value = 'shortlist';
charlieSel.dispatchEvent({type: 'change'});
const deltaSel = env.get('results').querySelectorAll('select')
    .find(sel => sel.attrs['aria-label'] === 'Review status for DELTA');
deltaSel.value = 'reject';
deltaSel.dispatchEvent({type: 'change'});
await settle();
const staleCharlie = env.pendingMarks.shift();
const staleDelta = env.pendingMarks.shift();

env.serverMarks.v2 = {status: 'callback'};
await env.w.loadCastingLibrary();
await settle();
staleCharlie.resolve({voice_id: 'v2', mark: {status: 'shortlist'}});
staleDelta.reject(new Error('old epoch error'));
await settle();
assert.equal(env.w.CastingLibrary.state().marks.v2.status, 'callback', 'stale pre-reload reply must not overwrite reloaded mark');
assert.equal(env.errors.length, 0, 'stale pre-reload error must not surface');

// Voice IDs matching Object.prototype names work cleanly with Map-backed markSeq.
const protoVoices = [
    {id: 'constructor', source: 'persona', book_id: 'B1', name: 'PROTO', description: 'Synthetic.',
     ref_text: 'Line.', preview_url: '/designed_voices/p.wav', audio_present: true,
     tags: {gender: 'Male', ages: ['Adult'], tones: ['calm'], textures: []}},
];
env = setup({voices: protoVoices});
await env.w.loadCastingLibrary();
await settle();
env.deferMarks = true;
const protoSel = env.get('results').querySelectorAll('select')
    .find(sel => sel.attrs['aria-label'] === 'Review status for PROTO');
protoSel.value = 'shortlist';
protoSel.dispatchEvent({type: 'change'});
protoSel.value = 'reject';
protoSel.dispatchEvent({type: 'change'});
await settle();
const pOld = env.pendingMarks.shift();
const pNew = env.pendingMarks.shift();
pNew.resolve({voice_id: 'constructor', mark: {status: 'reject'}});
await settle();
pOld.resolve({voice_id: 'constructor', mark: {status: 'shortlist'}});
await settle();
assert.equal(env.w.CastingLibrary.state().marks.constructor.status, 'reject');
''')
        self.assertTrue(receipt['passed'])

    def test_load_collections_rejects_stale_out_of_order_response(self):
        receipt = _run_node(r'''
const env = setup();
await env.w.loadCastingLibrary();
await settle();

// Start two overlapping GET /api/voice_library requests within the same s.epoch:
// 1) match-collection calls loadCollections() (older)
// 2) create-collection POSTs a new cast and calls loadCollections() (newer)
env.deferLibrary = true;
env.get('collection').value = 'Initial';
env.get('match-collection').click();
await settle();
assert.equal(env.pendingLibrary.length, 1);

env.get('collection-name').value = 'Created';
env.get('create-collection').click();
await settle();
assert.equal(env.pendingLibrary.length, 2);

const olderLib = env.pendingLibrary.shift();
const newerLib = env.pendingLibrary.shift();

// Newer response resolves first with ['Initial', 'Created'].
newerLib.resolve({casts: [{name: 'Initial', members: []}, {name: 'Created', members: []}], shared: []});
await settle();
assert.deepEqual(
    env.w.CastingLibrary.state().collections.map(c => c.name),
    ['Initial', 'Created']
);
assert.equal(env.get('collection').value, 'Created');

// Older response resolves late with only ['Initial']: must be ignored.
olderLib.resolve({casts: [{name: 'Initial', members: []}], shared: []});
await settle();
assert.deepEqual(
    env.w.CastingLibrary.state().collections.map(c => c.name),
    ['Initial', 'Created'],
    'stale loadCollections response must not clobber newer collections'
);
assert.equal(env.get('collection').value, 'Created');

// Reloading casting library mid-createCollection must not clobber reloaded selection/input.
env.deferLibrary = false;
let releaseCreate;
const origPost = env.w.API.post;
env.w.API.post = (url, body) => {
    if (url === '/api/voice_library/casts') {
        return new Promise(resolve => { releaseCreate = () => resolve({status: 'created'}); });
    }
    return origPost(url, body);
};
env.get('collection-name').value = 'LateCast';
env.get('create-collection').click();
await settle();
await env.w.loadCastingLibrary();
await settle();
const libGetsBeforeRelease = env.calls.filter(c => c[0] === 'GET' && c[1] === '/api/voice_library').length;
env.get('collection-name').value = 'FreshDraft';
releaseCreate();
await settle();
assert.equal(
    env.calls.filter(c => c[0] === 'GET' && c[1] === '/api/voice_library').length,
    libGetsBeforeRelease,
    'stale createCollection must not trigger a redundant loadCollections fetch after reload'
);
assert.equal(env.get('collection-name').value, 'FreshDraft', 'stale createCollection must not wipe new draft after reload');
assert.equal(env.get('create-collection').disabled, false, 'create-collection button must re-enable after stale finish');

// Reloading mid-createCollection's POST rejection must not show a stale error.
let rejectCreate;
env.w.API.post = (url, body) => {
    if (url === '/api/voice_library/casts') {
        return new Promise((_, reject) => { rejectCreate = () => reject(new Error('old create failed')); });
    }
    return origPost(url, body);
};
const errorsBeforeStaleCreate = env.errors.length;
env.get('collection-name').value = 'FailLate';
env.get('create-collection').click();
await settle();
await env.w.loadCastingLibrary();
await settle();
rejectCreate();
await settle();
assert.equal(env.errors.length, errorsBeforeStaleCreate, 'stale createCollection failure must not surface error after reload');

// Reloading mid-createCollection's await loadCollections() must not clear new draft or bump collectionEpoch.
env.w.API.post = origPost;
env.deferLibrary = true;
env.get('collection-name').value = 'MidLibReload';
env.get('create-collection').click();
await settle();
const libBeforeReload = env.pendingLibrary.shift();
const reloadPromise = env.w.loadCastingLibrary();
await settle();
const libFromReload = env.pendingLibrary.shift();
libFromReload.resolve({casts: [{name: 'Initial', members: []}], shared: []});
await reloadPromise;
await settle();
env.get('collection-name').value = 'KeepAfterLibReload';
const epochBeforeOldLib = env.w.CastingLibrary.state().collectionEpoch;
libBeforeReload.resolve({casts: [{name: 'Initial', members: []}, {name: 'MidLibReload', members: []}], shared: []});
await settle();
assert.equal(env.get('collection-name').value, 'KeepAfterLibReload');
assert.equal(env.w.CastingLibrary.state().collectionEpoch, epochBeforeOldLib);

// Stale loadCollections() inside createCollection superseded by match-collection must not cancel reviewCollection.
env.get('collection-name').value = 'SupersededCast';
env.get('create-collection').click();
await settle();
const createLib = env.pendingLibrary.shift();
env.get('collection').value = 'Initial';
env.get('match-collection').click();
await settle();
const matchLib = env.pendingLibrary.shift();
const epochBeforeSuperseded = env.w.CastingLibrary.state().collectionEpoch;
createLib.resolve({casts: [{name: 'Initial', members: []}, {name: 'SupersededCast', members: []}], shared: []});
await settle();
assert.equal(env.w.CastingLibrary.state().collectionEpoch, epochBeforeSuperseded);
assert.equal(env.get('collection-name').value, 'SupersededCast');
matchLib.resolve({casts: [{name: 'Initial', members: []}, {name: 'SupersededCast', members: []}], shared: []});
await settle();
''')
        self.assertTrue(receipt['passed'])


if __name__ == '__main__':
    unittest.main()
