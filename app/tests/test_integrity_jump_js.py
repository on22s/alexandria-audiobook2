"""Native integrity links reveal filtered targets and retain missing-row guidance."""
from pathlib import Path
import subprocess
import unittest
from tests.frontend_source import build_frontend_js_dir


class IntegrityJumpTests(unittest.TestCase):
    def test_jump_reveals_filtered_target_without_changing_filter_for_visible_or_missing_rows(self):
        source = (build_frontend_js_dir() / 'app-core.js')
        script = r'''
const fs = require('fs'), vm = require('vm'), assert = require('assert');
const source = fs.readFileSync(process.argv[1], 'utf8');
const scrolls = [], timers = [], toasts = [];
const filter = {checked: true}, tableClasses = new Set(['drift-only']);
const table = {classList: {toggle(name, enabled) {
    if (enabled) { tableClasses.add(name); } else { tableClasses.delete(name); }
}}};
const highlights = new Set();
const hidden = {
    style: {display: 'none'}, querySelector: () => null,
    scrollIntoView(options) { scrolls.push({...options}); },
    classList: {add: name => highlights.add(name), remove: name => highlights.delete(name)}
};
const visible = {...hidden, style: {display: ''}, querySelector: () => ({})};
const ctx = {
    document: {
        getElementById: id => ({'chk-drift-only': filter, 'chunks-table-body': table})[id],
        querySelector: q => q.includes('"0"') ? hidden : q.includes('"1"') ? visible : null,
        querySelectorAll: () => [hidden, visible]
    },
    showToast: (message, tone) => toasts.push([message, tone]),
    setTimeout: fn => timers.push(fn),
    t: (key, english, values) => english.replace('{number}', String(values.number))
};
vm.createContext(ctx);
vm.runInContext(source.slice(source.indexOf('function scrollToChunkRow('), source.indexOf('window._chunkPlayerObserver =')), ctx);
vm.runInContext(source.slice(source.indexOf('function applyDriftFilter('), source.indexOf('async function runDriftCheck(')), ctx);

ctx.scrollToChunkRow(0);
assert.equal(filter.checked, false);
assert.equal(hidden.style.display, '');
assert(!tableClasses.has('drift-only'));
assert.deepStrictEqual(scrolls, [{behavior: 'instant', block: 'center'}]);
assert(highlights.has('table-info'));
assert(toasts.some(([m]) => m.includes('entry 1')));
timers.shift()();
assert(!highlights.has('table-info'));

filter.checked = true;
ctx.applyDriftFilter();
ctx.scrollToChunkRow(1);
assert.equal(filter.checked, true);
assert.equal(scrolls.length, 2);
assert(tableClasses.has('drift-only'));
assert.equal(hidden.style.display, 'none');

ctx.scrollToChunkRow(9);
assert.equal(filter.checked, true);
assert.equal(scrolls.length, 2);
assert(tableClasses.has('drift-only'));
assert(toasts.some(([m]) => m.includes('Entry 10 is not in the table yet')));
'''
        result = subprocess.run(['node', '-e', script, str(source)], capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
