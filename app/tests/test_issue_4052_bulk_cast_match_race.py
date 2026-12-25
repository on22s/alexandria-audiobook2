"""Regression tests for #4052: bulk cast match race must not apply stale proposals under a new cast."""
from pathlib import Path
import subprocess
import unittest

SOURCE = Path(__file__).resolve().parent.parent / 'static/js/app-core.js'

HARNESS_PREFIX = r'''
const fs = require('fs');
const vm = require('vm');
const assert = require('assert');

const source = fs.readFileSync(process.argv[1], 'utf8');

function createHarness() {
    const panel = { innerHTML: '' };
    const select = { value: 'CastA' };
    const submitButton = { disabled: false, onclick: null };
    const posts = [];
    const statuses = [];
    let selectedBooks = ['book-one', 'book-two'];
    let activeMapping = { HeroA: 'voice_a' };
    let renderMembersCount = 0;

    const c = {
        window: null,
        _selectedCast: 'CastA',
        _voiceLibrary: { casts: [{ name: 'CastA', members: [] }, { name: 'CastB', members: [] }], shared: [] },
        castBulkScripts: [],
        document: {
            getElementById(id) {
                if (id === 'cast-panel') { return panel; }
                if (id === 'cast-select') { return select; }
                if (id === 'btn-cast-apply-bulk-submit') { return submitButton; }
                return null;
            },
            querySelectorAll(selector) {
                if (selector === '.cast-bulk-check:checked') {
                    return selectedBooks.map(name => ({ dataset: { name } }));
                }
                return [];
            },
        },
        escapeHtml: String,
        uiMessageMarkup: (_key, fallback) => fallback,
        clearVoiceSuggestions() {},
        _loadScriptList: async () => {},
        _getCastMatchPool: () => [],
        _renderCastMatchRows: proposals => proposals.map(p => `${p.character}:${p.match ? p.match.key : 'none'}`).join(','),
        _collectCastApplyMapping: () => ({ ...activeMapping }),
        getCastApplyWarningsHtml: () => '',
        describeApiError: info => info.message,
        setCastStatus: (html, isError) => statuses.push({ html, isError: Boolean(isError) }),
        API: {
            post(path, body) {
                return new Promise((resolve, reject) => {
                    posts.push({ path, body: JSON.parse(JSON.stringify(body)), resolve, reject });
                });
            },
        },
        t(key, english, values = {}) {
            return Object.keys(values).reduce(
                (text, name) => text.split(`{${name}}`).join(String(values[name])),
                String(english),
            );
        },
    };
    c.window = c;
    c.formatUiSafetyText = (key, english, values = {}) => c.t(key, english, values);
    c.tSafety = (key, english, values = {}) => ({ primary: c.t(key, english, values), secondary: null });
    vm.createContext(c);

    let start = source.indexOf('function showActionError(');
    vm.runInContext(source.slice(start, source.indexOf('function showConfirm(', start)), c);
    start = source.indexOf('function getSelectedCastObj()');
    vm.runInContext(source.slice(start, source.indexOf('async function createCast()', start)), c);
    const realRenderCastMembers = c.renderCastMembers;
    c.renderCastMembers = () => {
        renderMembersCount += 1;
        return realRenderCastMembers();
    };
    start = source.indexOf('async function openCastApplyBulk()');
    vm.runInContext(source.slice(start, source.indexOf('// Identity anchors that take over', start)), c);

    return {
        c,
        panel,
        select,
        submitButton,
        posts,
        statuses,
        setBooks(names) { selectedBooks = [...names]; },
        setMapping(mapping) { activeMapping = { ...mapping }; },
        changeCast(name) { select.value = name; c.onCastChange(); },
        getRenderMembersCount() { return renderMembersCount; },
        stubRenderCastMembers(fn) { c.renderCastMembers = fn; },
    };
}
'''


def _run_node(script_body: str) -> subprocess.CompletedProcess:
    code = (
        HARNESS_PREFIX
        + "\nlet __testFinished = false;\n"
        + "process.on('beforeExit', () => { assert(__testFinished, 'async test body never completed'); });\n"
        + "(async () => {\n"
        + script_body
        + "\n__testFinished = true;\n})().catch(error => { console.error(error); process.exitCode = 1; });\n"
    )
    return subprocess.run(['node', '-e', code, str(SOURCE)], capture_output=True, text=True, timeout=15)


class BulkCastMatchRaceJsTests(unittest.TestCase):
    def test_out_of_order_cast_switch_keeps_newer_cast_proposals_and_applies_newer_cast(self):
        result = _run_node(r'''
const h = createHarness();
h.setBooks(['book-one', 'book-two']);
const reqA = h.c.openCastApplyBulkMatch();
assert.strictEqual(h.posts.length, 1);
assert.strictEqual(h.posts[0].path, '/api/voice_library/match_bulk');
assert.strictEqual(h.posts[0].body.name, 'CastA');

h.changeCast('CastB');
h.setBooks(['book-three']);
const reqB = h.c.openCastApplyBulkMatch();
assert.strictEqual(h.posts.length, 2);
assert.strictEqual(h.posts[1].body.name, 'CastB');

// CastB resolves before CastA.
h.posts[1].resolve({ book_count: 1, proposals: [{ character: 'HeroB', match: { key: 'voice_b' } }] });
await reqB;
assert(h.panel.innerHTML.includes('Apply "CastB" to 1 selected book'), h.panel.innerHTML);
assert(h.panel.innerHTML.includes('HeroB:voice_b'), h.panel.innerHTML);

// Late CastA response arrives after CastB already rendered.
h.posts[0].resolve({ book_count: 2, proposals: [{ character: 'HeroA', match: { key: 'voice_a' } }] });
await reqA;
assert(h.panel.innerHTML.includes('Apply "CastB" to 1 selected book'), h.panel.innerHTML);
assert(h.panel.innerHTML.includes('HeroB:voice_b'), h.panel.innerHTML);
assert(!h.panel.innerHTML.includes('HeroA'), 'Stale CastA proposal overwrote CastB panel');
assert(!h.panel.innerHTML.includes('CastA'), 'Stale CastA heading overwrote CastB panel');

// Clicking Apply must post CastB with CastB's selected books.
h.setMapping({ HeroB: 'voice_b' });
const applyPromise = h.submitButton.onclick();
assert.strictEqual(h.posts.length, 3);
assert.strictEqual(h.posts[2].path, '/api/voice_library/apply_bulk');
assert.deepStrictEqual(h.posts[2].body, {
    cast: 'CastB',
    mapping: { HeroB: 'voice_b' },
    script_names: ['book-three'],
});
h.posts[2].resolve({ results: [{ name: 'book-three', count: 1 }] });
await applyPromise;
assert(h.panel.innerHTML.includes('cast "CastB"'), h.panel.innerHTML);
''')
        self.assertEqual(result.returncode, 0, result.stderr)

    def test_stale_match_ignored_after_cast_change_or_cycle_on_both_success_and_error(self):
        result = _run_node(r'''
// Direct _selectedCast mutation without starting a second match (success + error).
for (const outcome of ['resolve', 'reject']) {
    const h = createHarness();
    const pending = h.c.openCastApplyBulkMatch();
    h.c._selectedCast = 'CastB';
    h.panel.innerHTML = 'CastB view';
    const membersBefore = h.getRenderMembersCount();
    if (outcome === 'resolve') {
        h.posts[0].resolve({ book_count: 2, proposals: [{ character: 'HeroA', match: { key: 'voice_a' } }] });
    } else {
        h.posts[0].reject(new Error('stale network failure'));
    }
    await pending;
    assert.strictEqual(h.panel.innerHTML, 'CastB view');
    assert.strictEqual(h.statuses.length, 0);
    assert.strictEqual(h.getRenderMembersCount(), membersBefore);
}

// Cast cycle CastA -> CastB -> CastA invalidates in-flight CastA match.
for (const outcome of ['resolve', 'reject']) {
    const h = createHarness();
    const pending = h.c.openCastApplyBulkMatch();
    h.changeCast('CastB');
    h.changeCast('CastA');
    h.panel.innerHTML = 'CastA members after cycle';
    const membersBefore = h.getRenderMembersCount();
    if (outcome === 'resolve') {
        h.posts[0].resolve({ book_count: 2, proposals: [{ character: 'HeroA', match: { key: 'voice_a' } }] });
    } else {
        h.posts[0].reject(new Error('stale cycle failure'));
    }
    await pending;
    assert.strictEqual(h.panel.innerHTML, 'CastA members after cycle');
    assert.strictEqual(h.statuses.length, 0);
    assert.strictEqual(h.getRenderMembersCount(), membersBefore);
}

// onCastChange invalidates the token on its own even if renderCastMembers is stubbed.
{
    const h = createHarness();
    h.stubRenderCastMembers(() => {});
    const pending = h.c.openCastApplyBulkMatch();
    h.changeCast('CastB');
    h.changeCast('CastA');
    h.panel.innerHTML = 'Stubbed members';
    h.posts[0].resolve({ book_count: 2, proposals: [{ character: 'HeroA', match: { key: 'voice_a' } }] });
    await pending;
    assert.strictEqual(h.panel.innerHTML, 'Stubbed members');
}
''')
        self.assertEqual(result.returncode, 0, result.stderr)

    def test_same_cast_rapid_reinvoke_and_cancel_invalidate_older_requests(self):
        result = _run_node(r'''
// Rapid double invocation on the same cast: second wins over older resolve and older reject.
for (const olderOutcome of ['resolve', 'reject']) {
    const h = createHarness();
    h.setBooks(['book-old']);
    const first = h.c.openCastApplyBulkMatch();
    h.setBooks(['book-new']);
    const second = h.c.openCastApplyBulkMatch();
    assert.strictEqual(h.posts.length, 2);

    h.posts[1].resolve({ book_count: 1, proposals: [{ character: 'HeroNew', match: { key: 'voice_new' } }] });
    await second;
    const latestHtml = h.panel.innerHTML;
    assert(latestHtml.includes('HeroNew:voice_new'), latestHtml);

    const membersBefore = h.getRenderMembersCount();
    if (olderOutcome === 'resolve') {
        h.posts[0].resolve({ book_count: 1, proposals: [{ character: 'HeroOld', match: { key: 'voice_old' } }] });
    } else {
        h.posts[0].reject(new Error('older failure'));
    }
    await first;
    assert.strictEqual(h.panel.innerHTML, latestHtml);
    assert.strictEqual(h.statuses.length, 0);
    assert.strictEqual(h.getRenderMembersCount(), membersBefore);

    h.setMapping({ HeroNew: 'voice_new' });
    const applyPromise = h.submitButton.onclick();
    assert.deepStrictEqual(h.posts[2].body, {
        cast: 'CastA',
        mapping: { HeroNew: 'voice_new' },
        script_names: ['book-new'],
    });
    h.posts[2].resolve({ results: [{ name: 'book-new', count: 1 }] });
    await applyPromise;
}

// Cancel (renderCastMembers) invalidates an in-flight bulk match.
{
    const h = createHarness();
    const pending = h.c.openCastApplyBulkMatch();
    h.c.renderCastMembers();
    const cancelledHtml = h.panel.innerHTML;
    h.posts[0].resolve({ book_count: 2, proposals: [{ character: 'HeroA', match: { key: 'voice_a' } }] });
    await pending;
    assert.strictEqual(h.panel.innerHTML, cancelledHtml);
}

// Reopening bulk book picker invalidates an in-flight bulk match.
{
    const h = createHarness();
    const pending = h.c.openCastApplyBulkMatch();
    await h.c.openCastApplyBulk();
    const pickerHtml = h.panel.innerHTML;
    h.posts[0].resolve({ book_count: 2, proposals: [{ character: 'HeroA', match: { key: 'voice_a' } }] });
    await pending;
    assert.strictEqual(h.panel.innerHTML, pickerHtml);
}
''')
        self.assertEqual(result.returncode, 0, result.stderr)

    def test_captured_cast_passed_to_submit_and_normal_same_cast_flow_preserved(self):
        result = _run_node(r'''
// Captured cast is passed to submitCastApplyBulk even if _selectedCast mutates before Apply click.
{
    const h = createHarness();
    h.setBooks(['book-one', 'book-two']);
    const pending = h.c.openCastApplyBulkMatch();
    h.posts[0].resolve({ book_count: 2, proposals: [{ character: 'HeroA', match: { key: 'voice_a' } }] });
    await pending;
    assert(h.panel.innerHTML.includes('Apply "CastA" to 2 selected books'), h.panel.innerHTML);

    // Mutate live selection without re-rendering panel.
    h.c._selectedCast = 'CastB';
    h.setMapping({ HeroA: 'voice_a' });
    const applyPromise = h.submitButton.onclick();
    assert.strictEqual(h.posts.length, 2);
    assert.strictEqual(h.posts[1].path, '/api/voice_library/apply_bulk');
    assert.strictEqual(h.posts[1].body.cast, 'CastA');
    assert.deepStrictEqual(h.posts[1].body.script_names, ['book-one', 'book-two']);
    h.posts[1].resolve({ results: [{ name: 'book-one', count: 1 }, { name: 'book-two', count: 1 }] });
    await applyPromise;
    assert(h.panel.innerHTML.includes('Applied to 2 books'), h.panel.innerHTML);
    assert(h.panel.innerHTML.includes('cast "CastA"'), h.panel.innerHTML);

    // Direct 1-arg call still defaults to window._selectedCast for backward compatibility.
    const directPromise = h.c.submitCastApplyBulk(['book-three']);
    assert.strictEqual(h.posts.length, 3);
    assert.strictEqual(h.posts[2].body.cast, 'CastB');
    h.posts[2].resolve({ results: [{ name: 'book-three', count: 1 }] });
    await directPromise;
}

// Empty cast returns early without posting.
{
    const h = createHarness();
    h.c._selectedCast = '';
    await h.c.openCastApplyBulkMatch();
    await h.c.submitCastApplyBulk(['book-one']);
    await h.c.submitCastApplyBulk(['book-one'], '');
    assert.strictEqual(h.posts.length, 0);
}

// Normal current error still reports failure and returns to cast members.
{
    const h = createHarness();
    const membersBefore = h.getRenderMembersCount();
    const pending = h.c.openCastApplyBulkMatch();
    h.posts[0].reject(new Error('server error'));
    await pending;
    assert.strictEqual(h.statuses.length, 1);
    assert.strictEqual(h.statuses[0].isError, true);
    assert(h.statuses[0].html.includes('Matching cast voices to saved books failed'), h.statuses[0].html);
    assert.strictEqual(h.getRenderMembersCount(), membersBefore + 1);
}
''')
        self.assertEqual(result.returncode, 0, result.stderr)


if __name__ == '__main__':
    unittest.main()
