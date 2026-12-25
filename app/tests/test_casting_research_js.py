"""Run the casting research module (#1532) with the production app handlers.

The fixture drives app-casting-research.js and app-casting.js together against
the existing dependency-free DOM; it is handler coverage, not browser QA.
"""
from pathlib import Path
import json
import shutil
import subprocess
import unittest


NODE = shutil.which('node')


@unittest.skipUnless(NODE, 'node is not installed')
class CastingResearchJsTests(unittest.TestCase):
    def run_fixture(self, name):
        root = Path(__file__).resolve().parents[2]
        result = subprocess.run([NODE, str(Path(__file__).with_name(name)), str(root)],
                                capture_output=True, text=True, encoding='utf-8', timeout=120)
        self.assertEqual(0, result.returncode, result.stdout + result.stderr)
        return json.loads(result.stdout)

    def run_research_scenario(self, scenario):
        root = Path(__file__).resolve().parents[2]
        fixture_path = Path(__file__).with_name('casting_research_fixture.js')
        fixture_source = fixture_path.read_text(encoding='utf-8')
        marker = '\n(async () => {\n'
        stop = fixture_source.index(marker)
        script = (
            fixture_source[:stop]
            + '\n(async () => {\n'
            + scenario
            + '\n    console.log(JSON.stringify({passed: true, assertions}));\n'
            + '})().catch(error => { console.error(error); process.exit(1); });\n'
        )
        result = subprocess.run(
            [NODE, '-e', script, 'casting_research_scenario', str(root)],
            capture_output=True, text=True, encoding='utf-8', timeout=120,
        )
        self.assertEqual(0, result.returncode, result.stdout + result.stderr)
        receipt = json.loads(result.stdout)
        self.assertTrue(receipt['passed'])
        self.assertGreater(receipt['assertions'], 0)
        return receipt

    def test_research_module_covers_filters_bulk_undo_views_paging_and_playback(self):
        receipt = self.run_fixture('casting_research_fixture.js')
        self.assertTrue(receipt['passed'])
        self.assertGreaterEqual(receipt['assertions'], 100)

    def test_app_casting_still_works_without_the_research_module(self):
        receipt = self.run_fixture('casting_ui_fixture.js')
        self.assertTrue(receipt['passed'])
        self.assertGreaterEqual(receipt['assertions'], 70)

    def test_clear_marks_aborts_when_epoch_changes_during_confirm(self):
        self.run_research_scenario("""
            const env = setup();
            await env.w.loadCastingLibrary(); await settle();
            await change(env, cardCheckbox(env, 'persona/dh/echo'), true);
            await change(env, $(env, 'research-clear-shape'), 'stars');
            await change(env, $(env, 'research-clear-color'), 'red');
            let releaseConfirm;
            env.w.showConfirm = () => new Promise(resolve => { releaseConfirm = resolve; });
            const epochBefore = env.w.CastingLibrary.state().epoch;
            const pendingClear = click(env, $(env, 'research-clear-marks'));
            ok(typeof releaseConfirm === 'function', 'clearMarks opened confirm dialog');
            await env.w.loadCastingLibrary(); await settle();
            ok(env.w.CastingLibrary.state().epoch > epochBefore, 'reload incremented library epoch');
            ok(env.w.CastingLibrary.state().research.state().selection.has('persona/dh/echo'),
               'selection survived reload so only epoch changed');
            eq(env.w.CastingLibrary.state().research.state().needsReload, false,
               'reload cleared needsReload so only epoch guard can stop the stale confirm');
            const beforeCalls = batchCalls(env).length;
            const beforeToasts = env.toasts.length;
            releaseConfirm(true);
            await pendingClear;
            await env.w.CastingLibrary.state().research.state().chain;
            eq(batchCalls(env).length, beforeCalls, 'stale epoch confirmation must not post marks batch');
            eq(env.serverMarks['persona/dh/echo'].stars, ['red', 'blue'], 'server stars remain unchanged');
            eq(env.w.CastingLibrary.state().marks['persona/dh/echo'].stars, ['red', 'blue'], 'local stars remain unchanged');
            eq(env.w.CastingLibrary.state().research.state().undo.length, 0, 'aborted clear adds no undo entry');
            const addedToasts = env.toasts.slice(beforeToasts);
            eq(addedToasts.length, 1, 'exactly one stale-state warning toast is shown');
            eq(addedToasts[0][0], 'warning', 'stale-state toast uses warning severity');
            eq(addedToasts[0][1], env.w.t('safety.research.selection_changed',
               'The selection, Trash mode or library changed. Review the selection before deleting.'),
               'clearMarks reuses the lifecycle stale-state warning');
        """)

    def test_clear_marks_aborts_when_mode_changes_during_confirm(self):
        self.run_research_scenario("""
            const expectedWarning = env => env.w.t('safety.research.selection_changed',
                'The selection, Trash mode or library changed. Review the selection before deleting.');

            // 1. UI mode switch via View trash while confirm is open.
            let env = setup();
            await env.w.loadCastingLibrary(); await settle();
            await change(env, cardCheckbox(env, 'persona/dh/echo'), true);
            await change(env, $(env, 'research-clear-shape'), 'stars');
            await change(env, $(env, 'research-clear-color'), 'red');
            let releaseConfirm;
            env.w.showConfirm = () => new Promise(resolve => { releaseConfirm = resolve; });
            let pending = click(env, $(env, 'research-clear-marks'));
            await click(env, $(env, 'research-view-trash'));
            let beforeCalls = batchCalls(env).length;
            let beforeToasts = env.toasts.length;
            releaseConfirm(true);
            await pending;
            await env.w.CastingLibrary.state().research.state().chain;
            eq(batchCalls(env).length, beforeCalls, 'UI mode switch aborts clearMarks');
            eq(env.serverMarks['persona/dh/echo'].stars, ['red', 'blue']);
            eq(env.toasts.slice(beforeToasts), [['warning', expectedWarning(env)]]);

            // 2. Isolated active -> trashed mode change with same epoch and identical selection.
            env = setup();
            await env.w.loadCastingLibrary(); await settle();
            await change(env, cardCheckbox(env, 'persona/dh/echo'), true);
            await change(env, $(env, 'research-clear-shape'), 'stars');
            await change(env, $(env, 'research-clear-color'), 'red');
            releaseConfirm = null;
            env.w.showConfirm = () => new Promise(resolve => { releaseConfirm = resolve; });
            pending = click(env, $(env, 'research-clear-marks'));
            env.w.CastingLibrary.state().mode = 'trashed';
            beforeCalls = batchCalls(env).length;
            beforeToasts = env.toasts.length;
            releaseConfirm(true);
            await pending;
            await env.w.CastingLibrary.state().research.state().chain;
            eq(batchCalls(env).length, beforeCalls, 'isolated mode change aborts clearMarks even when selection and epoch match');
            eq(env.serverMarks['persona/dh/echo'].stars, ['red', 'blue']);
            eq(env.toasts.slice(beforeToasts), [['warning', expectedWarning(env)]]);

            // 3. Isolated trashed -> active mode change with same epoch and identical selection.
            env = setup();
            await env.w.loadCastingLibrary(); await settle();
            await change(env, cardCheckbox(env, 'persona/dh/echo'), true);
            await click(env, $(env, 'research-trash'));
            await click(env, $(env, 'research-view-trash'));
            await change(env, cardCheckbox(env, 'persona/dh/echo'), true);
            await change(env, $(env, 'research-clear-shape'), 'stars');
            await change(env, $(env, 'research-clear-color'), 'red');
            releaseConfirm = null;
            env.w.showConfirm = () => new Promise(resolve => { releaseConfirm = resolve; });
            pending = click(env, $(env, 'research-clear-marks'));
            env.w.CastingLibrary.state().mode = 'active';
            beforeCalls = batchCalls(env).length;
            beforeToasts = env.toasts.length;
            releaseConfirm(true);
            await pending;
            await env.w.CastingLibrary.state().research.state().chain;
            eq(batchCalls(env).length, beforeCalls, 'trashed-to-active mode change aborts clearMarks');
            eq(env.serverMarks['persona/dh/echo'].stars, ['red', 'blue']);
            eq(env.toasts.slice(beforeToasts), [['warning', expectedWarning(env)]]);
        """)

    def test_clear_marks_aborts_when_selection_changes_during_confirm(self):
        self.run_research_scenario("""
            const expectedWarning = env => env.w.t('safety.research.selection_changed',
                'The selection, Trash mode or library changed. Review the selection before deleting.');

            // 1. Target deselected during confirm ({echo} -> {}).
            let env = setup();
            await env.w.loadCastingLibrary(); await settle();
            await change(env, cardCheckbox(env, 'persona/dh/echo'), true);
            await change(env, $(env, 'research-clear-shape'), 'stars');
            await change(env, $(env, 'research-clear-color'), 'red');
            let releaseConfirm;
            env.w.showConfirm = () => new Promise(resolve => { releaseConfirm = resolve; });
            let pending = click(env, $(env, 'research-clear-marks'));
            await change(env, cardCheckbox(env, 'persona/dh/echo'), false);
            let beforeCalls = batchCalls(env).length;
            let beforeToasts = env.toasts.length;
            releaseConfirm(true);
            await pending;
            await env.w.CastingLibrary.state().research.state().chain;
            eq(batchCalls(env).length, beforeCalls, 'deselecting target aborts clearMarks');
            eq(env.serverMarks['persona/dh/echo'].stars, ['red', 'blue']);
            eq(env.toasts.slice(beforeToasts), [['warning', expectedWarning(env)]]);

            // 2. Selection replaced with same count ({echo} -> {abel}).
            env = setup();
            await env.w.loadCastingLibrary(); await settle();
            await change(env, cardCheckbox(env, 'persona/dh/echo'), true);
            await change(env, $(env, 'research-clear-shape'), 'stars');
            await change(env, $(env, 'research-clear-color'), 'red');
            releaseConfirm = null;
            env.w.showConfirm = () => new Promise(resolve => { releaseConfirm = resolve; });
            pending = click(env, $(env, 'research-clear-marks'));
            await change(env, cardCheckbox(env, 'persona/dh/echo'), false);
            await change(env, cardCheckbox(env, 'persona/dh/abel'), true);
            beforeCalls = batchCalls(env).length;
            beforeToasts = env.toasts.length;
            releaseConfirm(true);
            await pending;
            await env.w.CastingLibrary.state().research.state().chain;
            eq(batchCalls(env).length, beforeCalls, 'same-size selection replacement aborts clearMarks');
            eq(env.serverMarks['persona/dh/echo'].stars, ['red', 'blue']);
            eq(env.toasts.slice(beforeToasts), [['warning', expectedWarning(env)]]);

            // 3. Partial deselect ({abel, echo} -> {abel}).
            env = setup({marks: {
                'persona/dh/abel': {stars: ['red']},
                'persona/dh/echo': {stars: ['red', 'blue']},
            }});
            await env.w.loadCastingLibrary(); await settle();
            await change(env, cardCheckbox(env, 'persona/dh/abel'), true);
            await change(env, cardCheckbox(env, 'persona/dh/echo'), true);
            await change(env, $(env, 'research-clear-shape'), 'stars');
            await change(env, $(env, 'research-clear-color'), 'red');
            releaseConfirm = null;
            env.w.showConfirm = () => new Promise(resolve => { releaseConfirm = resolve; });
            pending = click(env, $(env, 'research-clear-marks'));
            await change(env, cardCheckbox(env, 'persona/dh/echo'), false);
            beforeCalls = batchCalls(env).length;
            beforeToasts = env.toasts.length;
            releaseConfirm(true);
            await pending;
            await env.w.CastingLibrary.state().research.state().chain;
            eq(batchCalls(env).length, beforeCalls, 'partial deselect aborts clearMarks');
            eq(env.serverMarks['persona/dh/abel'].stars, ['red']);
            eq(env.serverMarks['persona/dh/echo'].stars, ['red', 'blue']);
            eq(env.toasts.slice(beforeToasts), [['warning', expectedWarning(env)]]);

            // 4. Selection expanded while keeping original target ({echo} -> {echo, abel}).
            env = setup({marks: {
                'persona/dh/abel': {stars: ['red']},
                'persona/dh/echo': {stars: ['red', 'blue']},
            }});
            await env.w.loadCastingLibrary(); await settle();
            await change(env, cardCheckbox(env, 'persona/dh/echo'), true);
            await change(env, $(env, 'research-clear-shape'), 'stars');
            await change(env, $(env, 'research-clear-color'), 'red');
            releaseConfirm = null;
            env.w.showConfirm = () => new Promise(resolve => { releaseConfirm = resolve; });
            pending = click(env, $(env, 'research-clear-marks'));
            await change(env, cardCheckbox(env, 'persona/dh/abel'), true);
            beforeCalls = batchCalls(env).length;
            beforeToasts = env.toasts.length;
            releaseConfirm(true);
            await pending;
            await env.w.CastingLibrary.state().research.state().chain;
            eq(batchCalls(env).length, beforeCalls, 'selection expansion aborts clearMarks');
            eq(env.serverMarks['persona/dh/abel'].stars, ['red']);
            eq(env.serverMarks['persona/dh/echo'].stars, ['red', 'blue']);
            eq(env.toasts.slice(beforeToasts), [['warning', expectedWarning(env)]]);

            // 5. Same-size partial replacement ({abel, echo} -> {abel, aichel}) kills every->some mutants.
            env = setup({marks: {
                'persona/dh/abel': {stars: ['red']},
                'persona/dh/aichel': {stars: ['red']},
                'persona/dh/echo': {stars: ['red', 'blue']},
            }});
            await env.w.loadCastingLibrary(); await settle();
            await change(env, cardCheckbox(env, 'persona/dh/abel'), true);
            await change(env, cardCheckbox(env, 'persona/dh/echo'), true);
            await change(env, $(env, 'research-clear-shape'), 'stars');
            await change(env, $(env, 'research-clear-color'), 'red');
            releaseConfirm = null;
            env.w.showConfirm = () => new Promise(resolve => { releaseConfirm = resolve; });
            pending = click(env, $(env, 'research-clear-marks'));
            await change(env, cardCheckbox(env, 'persona/dh/echo'), false);
            await change(env, cardCheckbox(env, 'persona/dh/aichel'), true);
            beforeCalls = batchCalls(env).length;
            beforeToasts = env.toasts.length;
            releaseConfirm(true);
            await pending;
            await env.w.CastingLibrary.state().research.state().chain;
            eq(batchCalls(env).length, beforeCalls, 'same-size partial replacement aborts clearMarks');
            eq(env.serverMarks['persona/dh/abel'].stars, ['red']);
            eq(env.serverMarks['persona/dh/aichel'].stars, ['red']);
            eq(env.serverMarks['persona/dh/echo'].stars, ['red', 'blue']);
            eq(env.toasts.slice(beforeToasts), [['warning', expectedWarning(env)]]);
        """)

    def test_delete_confirm_aborts_on_selection_expansion_replacement_or_mode_change(self):
        self.run_research_scenario("""
            const expectedWarning = env => env.w.t('safety.research.selection_changed',
                'The selection, Trash mode or library changed. Review the selection before deleting.');

            // 1. Selection expansion ({echo} -> {echo, abel}) during permanent delete confirm.
            let env = setup();
            await env.w.loadCastingLibrary(); await settle();
            await change(env, cardCheckbox(env, 'persona/dh/abel'), true);
            await change(env, cardCheckbox(env, 'persona/dh/echo'), true);
            await click(env, $(env, 'research-trash'));
            await click(env, $(env, 'research-view-trash'));
            await change(env, cardCheckbox(env, 'persona/dh/echo'), true);
            let releaseConfirm;
            env.w.showConfirm = () => new Promise(resolve => { releaseConfirm = resolve; });
            let pending = click(env, $(env, 'research-delete'));
            await change(env, cardCheckbox(env, 'persona/dh/abel'), true);
            let beforeCalls = lifecycleCalls(env).length;
            let beforeToasts = env.toasts.length;
            releaseConfirm(true);
            await pending;
            await env.w.CastingLibrary.state().research.state().chain;
            eq(lifecycleCalls(env).length, beforeCalls, 'selection expansion aborts permanent delete');
            eq(env.serverMarks['persona/dh/echo'].lifecycle, 'trashed');
            eq(env.serverMarks['persona/dh/abel'].lifecycle, 'trashed');
            eq(env.toasts.slice(beforeToasts), [['warning', expectedWarning(env)]]);

            // 2. Selection replacement with same count ({echo} -> {abel}) during delete confirm.
            await click(env, $(env, 'research-clear-selection'));
            await change(env, cardCheckbox(env, 'persona/dh/echo'), true);
            releaseConfirm = null;
            pending = click(env, $(env, 'research-delete'));
            await change(env, cardCheckbox(env, 'persona/dh/echo'), false);
            await change(env, cardCheckbox(env, 'persona/dh/abel'), true);
            beforeCalls = lifecycleCalls(env).length;
            beforeToasts = env.toasts.length;
            releaseConfirm(true);
            await pending;
            await env.w.CastingLibrary.state().research.state().chain;
            eq(lifecycleCalls(env).length, beforeCalls, 'same-size replacement aborts permanent delete');
            eq(env.serverMarks['persona/dh/echo'].lifecycle, 'trashed');
            eq(env.toasts.slice(beforeToasts), [['warning', expectedWarning(env)]]);

            // 3. Isolated mode change with same epoch and selection during delete confirm.
            await click(env, $(env, 'research-clear-selection'));
            await change(env, cardCheckbox(env, 'persona/dh/echo'), true);
            releaseConfirm = null;
            pending = click(env, $(env, 'research-delete'));
            env.w.CastingLibrary.state().mode = 'active';
            beforeCalls = lifecycleCalls(env).length;
            beforeToasts = env.toasts.length;
            releaseConfirm(true);
            await pending;
            await env.w.CastingLibrary.state().research.state().chain;
            eq(lifecycleCalls(env).length, beforeCalls, 'isolated mode change aborts permanent delete');
            eq(env.serverMarks['persona/dh/echo'].lifecycle, 'trashed');
            eq(env.toasts.slice(beforeToasts), [['warning', expectedWarning(env)]]);

            // 4. Unchanged delete confirmation still succeeds.
            env.w.CastingLibrary.state().mode = 'trashed';
            releaseConfirm = null;
            pending = click(env, $(env, 'research-delete'));
            beforeCalls = lifecycleCalls(env).length;
            beforeToasts = env.toasts.length;
            releaseConfirm(true);
            await pending;
            await env.w.CastingLibrary.state().research.state().chain;
            eq(lifecycleCalls(env).length, beforeCalls + 1, 'unchanged delete confirmation dispatches');
            eq(env.serverMarks['persona/dh/echo'], {lifecycle: 'deleted'});
            eq(env.toasts.slice(beforeToasts), [], 'valid delete shows no warning toast');

            // 5. Queued lifecycle write aborts if selection changes while waiting behind an in-flight write.
            env = setup();
            await env.w.loadCastingLibrary(); await settle();
            await change(env, cardCheckbox(env, 'persona/dh/abel'), true);
            env.batchGate = new Promise(resolve => { env.releaseBatch = resolve; });
            const pendingMark = change(env, selectByLabel(env, 'Review status for ABEL'), 'callback');
            await settle();
            env.w.CastingLibrary.state().research.state().saving = false;
            $(env, 'research-trash').disabled = false;
            const queuedTrash = click(env, $(env, 'research-trash'));
            await change(env, cardCheckbox(env, 'persona/dh/echo'), true);
            const beforeQueued = lifecycleCalls(env).length;
            env.releaseBatch();
            await pendingMark;
            await queuedTrash;
            await env.w.CastingLibrary.state().research.state().chain;
            eq(lifecycleCalls(env).length, beforeQueued, 'queued lifecycle write aborts when selection changes before dispatch');
            eq(env.serverMarks['persona/dh/abel'].lifecycle, 'active');

            // Control for queued lifecycle: without a selection change, the queued trash dispatches.
            await click(env, $(env, 'research-clear-selection'));
            await change(env, cardCheckbox(env, 'persona/dh/abel'), true);
            env.batchGate = new Promise(resolve => { env.releaseBatch = resolve; });
            const pendingMark2 = change(env, selectByLabel(env, 'Review status for ABEL'), 'shortlist');
            await settle();
            env.w.CastingLibrary.state().research.state().saving = false;
            $(env, 'research-trash').disabled = false;
            const queuedTrash2 = click(env, $(env, 'research-trash'));
            const beforeQueued2 = lifecycleCalls(env).length;
            env.releaseBatch();
            await pendingMark2;
            await queuedTrash2;
            await env.w.CastingLibrary.state().research.state().chain;
            eq(lifecycleCalls(env).length, beforeQueued2 + 1, 'queued lifecycle control dispatches when selection stays unchanged');
            eq(env.serverMarks['persona/dh/abel'].lifecycle, 'trashed');
        """)

    def test_clear_marks_cancel_writes_nothing_and_shows_no_warning(self):
        self.run_research_scenario("""
            // 1. Cancel with unchanged state.
            let env = setup();
            await env.w.loadCastingLibrary(); await settle();
            await change(env, cardCheckbox(env, 'persona/dh/echo'), true);
            await change(env, $(env, 'research-clear-shape'), 'stars');
            await change(env, $(env, 'research-clear-color'), 'red');
            let releaseConfirm;
            env.w.showConfirm = () => new Promise(resolve => { releaseConfirm = resolve; });
            let pending = click(env, $(env, 'research-clear-marks'));
            let beforeCalls = batchCalls(env).length;
            let beforeToasts = env.toasts.length;
            releaseConfirm(false);
            await pending;
            await env.w.CastingLibrary.state().research.state().chain;
            eq(batchCalls(env).length, beforeCalls, 'cancelling unchanged clearMarks posts nothing');
            eq(env.serverMarks['persona/dh/echo'].stars, ['red', 'blue']);
            eq(env.toasts.slice(beforeToasts), [], 'cancelling unchanged clearMarks emits no warning');

            // 2. Cancel after epoch, mode, and selection all changed while confirm was open.
            releaseConfirm = null;
            pending = click(env, $(env, 'research-clear-marks'));
            await env.w.loadCastingLibrary(); await settle();
            await click(env, $(env, 'research-view-trash'));
            beforeCalls = batchCalls(env).length;
            beforeToasts = env.toasts.length;
            releaseConfirm(false);
            await pending;
            await env.w.CastingLibrary.state().research.state().chain;
            eq(batchCalls(env).length, beforeCalls, 'cancelling stale clearMarks posts nothing');
            eq(env.serverMarks['persona/dh/echo'].stars, ['red', 'blue']);
            eq(env.toasts.slice(beforeToasts), [], 'cancelling stale clearMarks emits no stale-state warning');
        """)

    def test_clear_marks_valid_confirmation_preserves_parity_in_active_and_trash_modes(self):
        self.run_research_scenario("""
            // 1. Active mode, single voice, one shape and colour.
            let env = setup();
            await env.w.loadCastingLibrary(); await settle();
            await change(env, cardCheckbox(env, 'persona/dh/echo'), true);
            await change(env, $(env, 'research-clear-shape'), 'stars');
            await change(env, $(env, 'research-clear-color'), 'red');
            let releaseConfirm;
            env.w.showConfirm = () => new Promise(resolve => { releaseConfirm = resolve; });
            let pending = click(env, $(env, 'research-clear-marks'));
            let beforeCalls = batchCalls(env).length;
            let beforeToasts = env.toasts.length;
            releaseConfirm(true);
            await pending;
            await env.w.CastingLibrary.state().research.state().chain;
            eq(batchCalls(env).length, beforeCalls + 1, 'valid active clearMarks dispatches one batch');
            eq(batchCalls(env).at(-1)[2].changes, [{
                voice_id: 'persona/dh/echo',
                patch: {stars: ['blue']},
                expected: {stars: ['red', 'blue']},
                expected_lifecycle: 'active',
            }]);
            eq(env.serverMarks['persona/dh/echo'].stars, ['blue']);
            eq(env.serverMarks['persona/dh/echo'].circles, ['blue']);
            eq(env.serverMarks['persona/dh/echo'].tags, ['keep']);
            eq(env.serverMarks['persona/dh/echo'].collections, ['Leads']);
            eq(env.serverMarks['persona/dh/echo'].status, 'callback');
            eq(env.toasts.slice(beforeToasts), [], 'valid clearMarks shows no warning toast');
            ok(!$(env, 'research-undo').disabled, 'valid clearMarks enables undo');

            // 2. Active mode, multiple voices, both shapes and all colours, same set in different insertion order.
            env = setup({marks: {
                'persona/dh/abel': {stars: ['amber'], circles: ['green'], tags: ['lead']},
                'persona/dh/echo': {stars: ['red', 'blue'], circles: ['blue'], tags: ['keep']},
            }});
            await env.w.loadCastingLibrary(); await settle();
            await change(env, cardCheckbox(env, 'persona/dh/abel'), true);
            await change(env, cardCheckbox(env, 'persona/dh/echo'), true);
            await change(env, $(env, 'research-clear-shape'), 'both');
            await change(env, $(env, 'research-clear-color'), 'all');
            releaseConfirm = null;
            env.w.showConfirm = () => new Promise(resolve => { releaseConfirm = resolve; });
            pending = click(env, $(env, 'research-clear-marks'));
            await change(env, cardCheckbox(env, 'persona/dh/abel'), false);
            await change(env, cardCheckbox(env, 'persona/dh/abel'), true);
            beforeCalls = batchCalls(env).length;
            beforeToasts = env.toasts.length;
            releaseConfirm(true);
            await pending;
            await env.w.CastingLibrary.state().research.state().chain;
            eq(batchCalls(env).length, beforeCalls + 1, 'identical selection set dispatches clearMarks');
            eq(env.serverMarks['persona/dh/abel'].stars, []);
            eq(env.serverMarks['persona/dh/abel'].circles, []);
            eq(env.serverMarks['persona/dh/abel'].tags, ['lead']);
            eq(env.serverMarks['persona/dh/echo'].stars, []);
            eq(env.serverMarks['persona/dh/echo'].circles, []);
            eq(env.serverMarks['persona/dh/echo'].tags, ['keep']);
            eq(env.toasts.slice(beforeToasts), []);

            // 3. Trash mode, trashed voice, unchanged across confirmation.
            env = setup();
            await env.w.loadCastingLibrary(); await settle();
            await change(env, cardCheckbox(env, 'persona/dh/echo'), true);
            await click(env, $(env, 'research-trash'));
            await click(env, $(env, 'research-view-trash'));
            await change(env, cardCheckbox(env, 'persona/dh/echo'), true);
            await change(env, $(env, 'research-clear-shape'), 'stars');
            await change(env, $(env, 'research-clear-color'), 'red');
            releaseConfirm = null;
            env.w.showConfirm = () => new Promise(resolve => { releaseConfirm = resolve; });
            pending = click(env, $(env, 'research-clear-marks'));
            beforeCalls = batchCalls(env).length;
            beforeToasts = env.toasts.length;
            releaseConfirm(true);
            await pending;
            await env.w.CastingLibrary.state().research.state().chain;
            eq(batchCalls(env).length, beforeCalls + 1, 'valid trash-mode clearMarks dispatches one batch');
            eq(batchCalls(env).at(-1)[2].changes, [{
                voice_id: 'persona/dh/echo',
                patch: {stars: ['blue']},
                expected: {stars: ['red', 'blue']},
                expected_lifecycle: 'trashed',
            }]);
            eq(env.serverMarks['persona/dh/echo'].stars, ['blue']);
            eq(env.toasts.slice(beforeToasts), []);
        """)

    def test_clear_marks_blocks_when_writing_and_aborts_if_queued_write_becomes_stale(self):
        self.run_research_scenario("""
            const expectedWarning = env => env.w.t('safety.research.selection_changed',
                'The selection, Trash mode or library changed. Review the selection before deleting.');

            // 1. Queued clearMarks behind an in-flight trash (microtask click race before st.saving turns true).
            let env = setup();
            await env.w.loadCastingLibrary(); await settle();
            await change(env, cardCheckbox(env, 'persona/dh/echo'), true);
            await change(env, $(env, 'research-clear-shape'), 'stars');
            await change(env, $(env, 'research-clear-color'), 'red');
            let releaseConfirm, releaseTrashPost;
            env.w.showConfirm = () => new Promise(resolve => { releaseConfirm = resolve; });
            const origPost1 = env.w.API.post;
            env.w.API.post = (url, body) => url === '/api/casting/lifecycle/batch'
                ? new Promise(resolve => { releaseTrashPost = () => resolve(origPost1(url, body)); })
                : origPost1(url, body);
            $(env, 'research-trash').click();
            $(env, 'research-clear-marks').click();
            await settle();
            const beforeBatch1 = batchCalls(env).length;
            const beforeToasts1 = env.toasts.length;
            releaseConfirm(true);
            await settle();
            releaseTrashPost();
            await settle();
            await env.w.CastingLibrary.state().research.state().chain;
            eq(batchCalls(env).length, beforeBatch1, 'queued clearMarks must not mutate a trashed deselected voice');
            eq(env.serverMarks['persona/dh/echo'].lifecycle, 'trashed');
            eq(env.serverMarks['persona/dh/echo'].stars, ['red', 'blue']);
            eq(env.toasts.slice(beforeToasts1), [['warning', expectedWarning(env)]]);

            // 2. Queued clearMarks behind an in-flight permanent delete (confirmQueue order).
            env = setup();
            await env.w.loadCastingLibrary(); await settle();
            await change(env, cardCheckbox(env, 'persona/dh/echo'), true);
            await click(env, $(env, 'research-trash'));
            await click(env, $(env, 'research-view-trash'));
            await change(env, cardCheckbox(env, 'persona/dh/echo'), true);
            await change(env, $(env, 'research-clear-shape'), 'stars');
            await change(env, $(env, 'research-clear-color'), 'red');
            let queue = Promise.resolve();
            const resolvers = [];
            env.w.showConfirm = () => {
                const promise = queue.then(() => new Promise(resolve => { resolvers.push(resolve); }));
                queue = promise.catch(() => {});
                return promise;
            };
            const origPost2 = env.w.API.post;
            let releaseDeletePost;
            env.w.API.post = (url, body) => url === '/api/casting/lifecycle/batch'
                ? new Promise(resolve => { releaseDeletePost = () => resolve(origPost2(url, body)); })
                : origPost2(url, body);
            $(env, 'research-delete').click();
            $(env, 'research-clear-marks').click();
            await settle();
            const beforeBatch2 = batchCalls(env).length;
            const beforeToasts2 = env.toasts.length;
            resolvers[0](true);
            await settle();
            resolvers[1](true);
            await settle();
            releaseDeletePost();
            await settle();
            await env.w.CastingLibrary.state().research.state().chain;
            eq(batchCalls(env).length, beforeBatch2, 'queued clearMarks behind delete posts nothing');
            eq(env.serverMarks['persona/dh/echo'], {lifecycle: 'deleted'});
            eq(env.toasts.slice(beforeToasts2), [['warning', expectedWarning(env)]]);

            // 3. clearMarks refuses to open confirm while st.saving or st.needsReload is true.
            env = setup();
            await env.w.loadCastingLibrary(); await settle();
            await change(env, cardCheckbox(env, 'persona/dh/echo'), true);
            let opened = false;
            env.w.showConfirm = async () => { opened = true; return true; };
            env.w.CastingLibrary.state().research.state().saving = true;
            $(env, 'research-clear-marks').disabled = false;
            await click(env, $(env, 'research-clear-marks'));
            eq(opened, false, 'clearMarks must not open confirm while saving');
            env.w.CastingLibrary.state().research.state().saving = false;
            env.w.CastingLibrary.state().research.state().needsReload = true;
            $(env, 'research-clear-marks').disabled = false;
            const beforeReloadToasts = env.toasts.length;
            await click(env, $(env, 'research-clear-marks'));
            eq(opened, false, 'clearMarks must not open confirm when reload is required');
            eq(env.toasts.slice(beforeReloadToasts).length, 1, 'needsReload emits one reload warning');
            eq(env.toasts.slice(beforeReloadToasts)[0][0], 'warning');

            // 4. Queued clearMarks behind an in-flight saveMark aborts after card checkbox deselect.
            env = setup();
            await env.w.loadCastingLibrary(); await settle();
            await change(env, cardCheckbox(env, 'persona/dh/echo'), true);
            await change(env, $(env, 'research-clear-shape'), 'stars');
            await change(env, $(env, 'research-clear-color'), 'red');
            releaseConfirm = null;
            env.w.showConfirm = () => new Promise(resolve => { releaseConfirm = resolve; });
            env.batchGate = new Promise(resolve => { env.releaseBatch = resolve; });
            const statusSelect = selectByLabel(env, 'Review status for ABEL');
            statusSelect.value = 'callback';
            statusSelect.dispatchEvent({type: 'change'});
            $(env, 'research-clear-marks').click();
            await settle();
            const beforeToasts4 = env.toasts.length;
            const beforeBatch4 = batchCalls(env).length;
            releaseConfirm(true);
            await settle();
            await change(env, cardCheckbox(env, 'persona/dh/echo'), false);
            env.releaseBatch();
            await settle();
            await env.w.CastingLibrary.state().research.state().chain;
            eq(batchCalls(env).length, beforeBatch4, 'queued clearMarks aborts when deselected while waiting');
            eq(env.serverMarks['persona/dh/echo'].stars, ['red', 'blue']);
            eq(env.toasts.slice(beforeToasts4), [['warning', expectedWarning(env)]]);

            // 5. Control: queued clearMarks behind an in-flight saveMark still succeeds when unchanged.
            env = setup();
            await env.w.loadCastingLibrary(); await settle();
            await change(env, cardCheckbox(env, 'persona/dh/echo'), true);
            await change(env, $(env, 'research-clear-shape'), 'stars');
            await change(env, $(env, 'research-clear-color'), 'red');
            releaseConfirm = null;
            env.w.showConfirm = () => new Promise(resolve => { releaseConfirm = resolve; });
            env.batchGate = new Promise(resolve => { env.releaseBatch = resolve; });
            const statusSelect2 = selectByLabel(env, 'Review status for ABEL');
            statusSelect2.value = 'shortlist';
            statusSelect2.dispatchEvent({type: 'change'});
            $(env, 'research-clear-marks').click();
            await settle();
            const beforeToasts5 = env.toasts.length;
            const beforeBatch5 = batchCalls(env).length;
            releaseConfirm(true);
            await settle();
            env.releaseBatch();
            await settle();
            await env.w.CastingLibrary.state().research.state().chain;
            eq(batchCalls(env).length, beforeBatch5 + 1, 'queued clearMarks control dispatches when unchanged');
            eq(env.serverMarks['persona/dh/echo'].stars, ['blue']);
            eq(env.toasts.slice(beforeToasts5), []);

            // 6. Localized warning uses the real safety.research.selection_changed catalog key.
            env = setup();
            const esMessages = JSON.parse(fs.readFileSync(path.join(root, 'app/static/i18n/ui.es-419.json'), 'utf8'));
            env.w.eval('uiCatalogs.set("es-419",{messages:' + JSON.stringify(esMessages) + '})');
            env.w.applyUiLocale('es-419');
            await env.w.loadCastingLibrary(); await settle();
            await change(env, cardCheckbox(env, 'persona/dh/echo'), true);
            releaseConfirm = null;
            env.w.showConfirm = () => new Promise(resolve => { releaseConfirm = resolve; });
            const pendingLoc = click(env, $(env, 'research-clear-marks'));
            await env.w.loadCastingLibrary(); await settle();
            const beforeLocToasts = env.toasts.length;
            releaseConfirm(true);
            await pendingLoc;
            await env.w.CastingLibrary.state().research.state().chain;
            eq(env.toasts.slice(beforeLocToasts), [['warning', esMessages['safety.research.selection_changed']]]);

            // 7. Confirming clearMarks while a reload GET is in flight (epoch incremented and needsReload true)
            // hits applyBulk's entry isCurrent guard and emits the stale-selection warning rather than reload-before-saving.
            env = setup();
            await env.w.loadCastingLibrary(); await settle();
            await change(env, cardCheckbox(env, 'persona/dh/echo'), true);
            await change(env, $(env, 'research-clear-shape'), 'stars');
            await change(env, $(env, 'research-clear-color'), 'red');
            releaseConfirm = null;
            env.w.showConfirm = () => new Promise(resolve => { releaseConfirm = resolve; });
            const pendingInFlight = click(env, $(env, 'research-clear-marks'));
            const origGet7 = env.w.API.get;
            let releaseReloadGet;
            env.w.API.get = url => url === '/api/casting/voices'
                ? new Promise(resolve => { releaseReloadGet = () => resolve(origGet7(url)); })
                : origGet7(url);
            const pendingReload = env.w.loadCastingLibrary();
            await settle();
            eq(env.w.CastingLibrary.state().research.state().needsReload, true, 'in-flight reload sets needsReload');
            const beforeInFlightCalls = batchCalls(env).length;
            const beforeInFlightToasts = env.toasts.length;
            releaseConfirm(true);
            await pendingInFlight;
            eq(batchCalls(env).length, beforeInFlightCalls, 'in-flight reload confirm posts nothing');
            eq(env.toasts.slice(beforeInFlightToasts), [['warning', expectedWarning(env)]],
               'entry isCurrent guard reports stale selection rather than reload-before-saving');
            releaseReloadGet();
            await pendingReload;
            await settle();
            await env.w.CastingLibrary.state().research.state().chain;
            eq(batchCalls(env).length, beforeInFlightCalls, 'completing reload still dispatches no stale clearMarks');
            eq(env.serverMarks['persona/dh/echo'].stars, ['red', 'blue']);
        """)


if __name__ == '__main__':
    unittest.main()
