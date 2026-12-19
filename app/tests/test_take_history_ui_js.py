"""Execute app-take-history.js snapshot rendering for ready, retired, deleted, and incomplete takes."""
import os
from pathlib import Path
import subprocess
import unittest

SOURCE = Path(os.environ.get(
    'TAKE_HISTORY_JS_SOURCE',
    Path(__file__).resolve().parent.parent / 'static/js/app-take-history.js',
))

HARNESS = r'''
const fs = require('fs');
const vm = require('vm');
const assert = require('assert');
const source = fs.readFileSync(process.argv[1], 'utf8');

class FakeElement {
    constructor(tag) {
        this.tagName = String(tag || 'div').toUpperCase();
        this.className = '';
        this.textContent = '';
        this.children = [];
        this.attributes = {};
        this.listeners = {};
        this.hidden = false;
        this.disabled = false;
        this.controls = false;
        this.preload = '';
        this.src = '';
        this.title = '';
        this.type = '';
        this.onclick = null;
    }
    append(...nodes) {
        for (const node of nodes) {
            this.children.push(node);
        }
    }
    replaceChildren(...nodes) {
        this.children = [...nodes];
    }
    setAttribute(name, value) {
        this.attributes[name] = String(value);
    }
    getAttribute(name) {
        return Object.prototype.hasOwnProperty.call(this.attributes, name) ? this.attributes[name] : null;
    }
    removeAttribute(name) {
        delete this.attributes[name];
    }
    addEventListener(event, handler) {
        (this.listeners[event] ||= []).push(handler);
    }
    querySelectorAll(selector) {
        const tag = String(selector).toUpperCase();
        const found = [];
        const walk = node => {
            for (const child of node.children || []) {
                if (child.tagName === tag) { found.push(child); }
                walk(child);
            }
        };
        walk(this);
        return found;
    }
}

const byId = {
    'editor-take-list': new FakeElement('div'),
    'editor-take-status': new FakeElement('div'),
    'editor-take-more': new FakeElement('button'),
    'editor-take-first': new FakeElement('button'),
    'editor-take-save': new FakeElement('button'),
    'editor-take-cancel': new FakeElement('button'),
};

const ctx = {
    URLSearchParams,
    Date,
    encodeURIComponent,
    window: null,
    console,
    chunkSnapshotBookToken: 'book-current-token',
    document: {
        getElementById: id => byId[id] || (byId[id] = new FakeElement('div')),
        createElement: tag => new FakeElement(tag),
    },
    t: (key, english, values = {}) => String(english).replace(
        /\{(\w+)\}/g, (match, name) => Object.prototype.hasOwnProperty.call(values, name) ? String(values[name]) : match
    ),
    uiMessage: (key, english, values = {}) => ({key, english, values}),
    renderUiMessage: (target, message) => {
        if (target) {
            target.textContent = typeof message === 'string' ? message : ctx.t(message.key, message.english, message.values);
        }
    },
    joinUiSentences: parts => parts.filter(Boolean).join(' '),
    getIntlUiLocale: () => 'en',
    getEditorReviewTarget: () => ({chunk: {id: 0, uid: 'line-1', audio_path: 'audio/0.wav', take: 2, text: 'Hello', instruct: 'Calm.', speaker: 'Narrator'}}),
    getChunkAudioIdentity: chunk => chunk.audio_path || '',
    isEditorEditPending: () => false,
    showToast: () => {},
    showActionError: () => {},
    API: {get: async () => ({}), post: async () => ({})},
};
ctx.window = ctx;
vm.createContext(ctx);
vm.runInContext(source, ctx);

const usage = {records: 1, max_records: 4096, bytes: 4844, max_bytes: 1024 * 1024 * 1024};
const retiredRecord = {
    version: 'a'.repeat(32),
    sha256: 'b'.repeat(64),
    book_token: 'book-current-token',
    book_label: 'Old Book',
    uid: 'line-1',
    take: 1,
    state: 'retired',
    read_only: true,
    protected: true,
    created: 1700000000,
    speaker: 'Narrator',
    text: 'Retired line text.',
    has_restore_evidence: true,
    speech_evidence: {state: 'not_recorded'},
};
const readyRecord = {
    version: 'c'.repeat(32),
    sha256: 'd'.repeat(64),
    book_token: 'book-current-token',
    book_label: 'Current Book',
    uid: 'line-1',
    take: 2,
    state: 'ready',
    read_only: false,
    protected: false,
    created: 1700000100,
    speaker: 'Narrator',
    text: 'Ready line text.',
    has_restore_evidence: true,
    speech_evidence: {state: 'not_recorded'},
};
const deletedRecord = {
    version: 'e'.repeat(32),
    sha256: 'f'.repeat(64),
    book_token: 'book-current-token',
    book_label: 'Current Book',
    uid: 'line-1',
    take: 3,
    state: 'deleted',
    read_only: false,
    protected: false,
    created: 1700000200,
    speaker: 'Narrator',
    text: 'Deleted line text.',
    has_restore_evidence: false,
    speech_evidence: {state: 'not_recorded'},
};
const incompleteRecord = {
    version: '1'.repeat(32),
    sha256: '2'.repeat(64),
    book_token: 'book-current-token',
    book_label: 'Current Book',
    uid: 'line-1',
    take: 4,
    state: 'incomplete',
    read_only: false,
    protected: false,
    created: 1700000300,
    speaker: 'Narrator',
    text: 'Incomplete line text.',
    has_restore_evidence: false,
    speech_evidence: {state: 'not_recorded'},
};

ctx.renderEditorTakeSnapshots(
    {
        total: 4,
        usage,
        restore_supported: true,
        next_offset: null,
        records: [retiredRecord, readyRecord, deletedRecord, incompleteRecord],
    },
    'book-current-token',
    'identity-1',
);

const items = byId['editor-take-list'].children;
assert.strictEqual(items.length, 4);

// 1. Retired / read-only record: renders <audio>, clean audition-only status, zero Restore/Purge/mutating buttons
const retiredItem = items[0];
const retiredAudio = retiredItem.querySelectorAll('audio');
assert.strictEqual(retiredAudio.length, 1, 'retired take must render <audio> player for auditioning');
assert.strictEqual(retiredAudio[0].controls, true);
assert(retiredAudio[0].src.includes(`/api/take_snapshots/${retiredRecord.version}/audio?`), retiredAudio[0].src);
const retiredEvidence = retiredItem.children[2].textContent;
assert(!retiredEvidence.includes('Not available for audition or restoration'), retiredEvidence);
assert(retiredEvidence.includes('audition only'), retiredEvidence);
const retiredButtons = retiredItem.querySelectorAll('button');
assert.strictEqual(retiredButtons.length, 0, 'retired take must suppress Restore and all mutating/purge buttons');

// Also verify read_only=true alone (even if state were 'ready') suppresses Restore and mutating buttons
ctx.renderEditorTakeSnapshots(
    {
        total: 1,
        usage,
        restore_supported: true,
        next_offset: null,
        records: [{...readyRecord, read_only: true}],
    },
    'book-current-token',
    'identity-2',
);
const readOnlyItem = byId['editor-take-list'].children[0];
assert.strictEqual(readOnlyItem.querySelectorAll('audio').length, 1);
assert.strictEqual(readOnlyItem.querySelectorAll('button').length, 0);

// 2. Ready record: renders <audio>, Restore, Protect, and Delete buttons
const readyItem = items[1];
assert.strictEqual(readyItem.querySelectorAll('audio').length, 1);
const readyBtnTexts = readyItem.querySelectorAll('button').map(b => b.textContent);
assert(readyBtnTexts.includes('Check & restore'), readyBtnTexts.join(', '));
assert(readyBtnTexts.includes('Protect'), readyBtnTexts.join(', '));
assert(readyBtnTexts.includes('Delete with undo'), readyBtnTexts.join(', '));

// 3. Deleted record: no <audio>, unavailable evidence, Undo + Purge buttons
const deletedItem = items[2];
assert.strictEqual(deletedItem.querySelectorAll('audio').length, 0);
assert(deletedItem.children[2].textContent.includes('Not available for audition or restoration'));
const deletedBtnTexts = deletedItem.querySelectorAll('button').map(b => b.textContent);
assert(deletedBtnTexts.includes('Undo deletion'), deletedBtnTexts.join(', '));
assert(deletedBtnTexts.includes('Remove permanently…'), deletedBtnTexts.join(', '));

// 4. Incomplete record: no <audio>, unavailable evidence, Remove incomplete copy button
const incompleteItem = items[3];
assert.strictEqual(incompleteItem.querySelectorAll('audio').length, 0);
assert(incompleteItem.children[2].textContent.includes('Not available for audition or restoration'));
const incompleteBtnTexts = incompleteItem.querySelectorAll('button').map(b => b.textContent);
assert.deepStrictEqual(incompleteBtnTexts, ['Remove incomplete copy…']);
'''


class TakeHistoryUiJsTests(unittest.TestCase):
    def test_retired_take_renders_audio_and_hides_restore_and_mutating_buttons(self):
        proc = subprocess.run(
            ['node', '-e', HARNESS, str(SOURCE)],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(0, proc.returncode, f'stdout:\n{proc.stdout}\nstderr:\n{proc.stderr}')


if __name__ == '__main__':
    unittest.main()
