"""Actual reload log selection with reversed requests, live polling, and stale restores."""
import unittest
from tests import test_task_reattachment as fixture


class CompletedLogHydrationTests(unittest.TestCase):
    run_js=fixture.TaskReattachmentJsTests.run_js

    def test_response_order_does_not_select_shared_log_and_shared_pane_written_once(self):
        self.run_js(r"""
const names=['script','batch_script','review','batch_review','nicknames'];
let writes=0,text='';const pane=el('script-logs');Object.defineProperty(pane,'innerText',{get:()=>text,set:v=>{writes++;text=v;}});
for(const order of [names,names.slice().reverse()]){
 const pending={};writes=0;text='existing';statuses=Object.fromEntries(names.map(name=>[name,{running:false}]));
 ctx.API.get=path=>path==='/api/status'?Promise.resolve(statuses):new Promise(resolve=>{
  const name=path.split('/').at(-1);if(names.includes(name)){pending[name]=resolve;}else{resolve({running:false,logs:[]});}});
 const restore=ctx.reattachRunningPollers();for(let i=0;i<8;i++){await Promise.resolve();}assert.strictEqual(writes,0);
 for(const name of order){pending[name]({running:false,start_time:name==='script'?200:100,logs:[name+' output']});}
 await restore;assert.strictEqual(writes,1);assert.strictEqual(text,'script output');assert.strictEqual(pane.title,'Restored script logs');
}
""")

    def test_timestamp_ties_missing_times_empty_logs_and_failed_request_have_fixed_selection(self):
        self.run_js(r"""
statuses={};let rows={script:{start_time:100,logs:['script']},review:{start_time:200,logs:['review']},nicknames:{start_time:300,logs:[]}};
ctx.API.get=async path=>path==='/api/status'?statuses:{running:false,logs:[],...(rows[path.split('/').at(-1)]||{})};
await ctx.reattachRunningPollers();assert.strictEqual(el('script-logs').innerText,'review');
rows={script:{start_time:200,logs:['first']},review:{start_time:200,logs:['tie']}};await ctx.reattachRunningPollers();assert.strictEqual(el('script-logs').innerText,'first');
rows={script:{logs:['missing']},review:{start_time:'999',logs:['not numeric']}};await ctx.reattachRunningPollers();assert.strictEqual(el('script-logs').innerText,'missing');
rows={batch_script:{logs:['available']}};ctx.API.get=async path=>{if(path==='/api/status'){return statuses;}if(path.endsWith('/script')){throw Error('unavailable');}return {running:false,logs:[],...(rows[path.split('/').at(-1)]||{})};};
await ctx.reattachRunningPollers();assert.strictEqual(el('script-logs').innerText,'Earlier log history could not be loaded. Check the connection, then reload.');
""")

    def test_active_shared_task_prevents_idle_hydration_and_newly_running_status_reattaches(self):
        self.run_js(r"""
statuses={review:{running:true}};el('script-logs').innerText='live review';
await ctx.reattachRunningPollers();assert.strictEqual(el('script-logs').innerText,'live review');assert(calls.includes('review'));
statuses={review:{running:false}};calls.length=0;ctx.API.get=async path=>path==='/api/status'?statuses:{running:path.endsWith('/review'),logs:['older snapshot'],start_time:100};
await ctx.reattachRunningPollers();assert.strictEqual(el('script-logs').innerText,'live review');assert(calls.includes('review'));
""")

    def test_poll_generation_change_preserves_new_live_content_in_only_its_pane(self):
        self.run_js(r"""
ctx._pollGen={};statuses={};let resolveScript;
ctx.API.get=path=>path==='/api/status'?Promise.resolve(statuses):path.endsWith('/script')?new Promise(r=>resolveScript=r):Promise.resolve({running:false,logs:path.endsWith('/persona')?['restored persona']:[],start_time:100});
const restore=ctx.reattachRunningPollers();for(let i=0;i<8;i++){await Promise.resolve();}
ctx._pollGen['logs:script']=1;el('script-logs').innerText='new live script';resolveScript({running:false,logs:['old script'],start_time:200});await restore;
assert.strictEqual(el('script-logs').innerText,'new live script');assert.strictEqual(el('voices-logs').innerText,'restored persona');
""")

    def test_older_restore_cannot_overwrite_newer_restore(self):
        self.run_js(r"""
statuses={};let resolveOld,count=0;
ctx.API.get=path=>path==='/api/status'?Promise.resolve(statuses):path.endsWith('/script')?(++count===1?new Promise(r=>resolveOld=r):Promise.resolve({running:false,logs:['new restore'],start_time:200})):Promise.resolve({running:false,logs:[]});
const old=ctx.reattachRunningPollers();for(let i=0;i<8;i++){await Promise.resolve();}
await ctx.reattachRunningPollers();assert.strictEqual(el('script-logs').innerText,'new restore');
resolveOld({running:false,logs:['late old restore'],start_time:100});await old;assert.strictEqual(el('script-logs').innerText,'new restore');
""")

    def test_idle_discovery_fetches_each_full_task_status_once(self):
        self.run_js(r"""
statuses={};await ctx.reattachRunningPollers();
assert.strictEqual(requests.length,10);assert.strictEqual(new Set(requests).size,10);assert.strictEqual(requests[0],'/api/status');
assert.deepStrictEqual(requests.slice(1).sort(),['script','batch_script','review','batch_review','nicknames','cast_list','persona','audio','voicelab'].map(name=>'/api/status/'+name).sort());
""")


MESSAGE = 'Earlier log history could not be loaded. Check the connection, then reload.'


class CompletedLogHydrationDiagnosticTests(unittest.TestCase):
    """A failed per-pane hydration reports itself instead of showing an older run."""

    run_js = fixture.TaskReattachmentJsTests.run_js

    def test_every_pane_failure_writes_the_localized_line_and_keeps_title_empty(self):
        self.run_js(r"""
const M='Earlier log history could not be loaded. Check the connection, then reload.';
statuses={};
ctx.API.get=async path=>{if(path==='/api/status'){return statuses;}throw Error('offline');};
await ctx.reattachRunningPollers();
for(const id of ['script-logs','voices-logs','audio-logs','voicelab-logs']){
  assert.strictEqual(el(id).innerText,M,id);
  assert.strictEqual(el(id).title,'',id);
}
""")

    def test_newest_failed_hydration_never_shows_an_older_run_log(self):
        self.run_js(r"""
const M='Earlier log history could not be loaded. Check the connection, then reload.';
// Real /api/status shape: lifecycle fields plus start_time for tasks that carry it.
statuses={review:{running:false,ownership_unconfirmed:false,status:'failed',start_time:200},
          script:{running:false,ownership_unconfirmed:false,status:'idle',start_time:100}};
ctx.API.get=async path=>{
  if(path==='/api/status'){return statuses;}
  if(path.endsWith('/review')){throw Error('503');}
  if(path.endsWith('/script')){return {running:false,start_time:100,logs:['older script log']};}
  return {running:false,logs:[]};
};
await ctx.reattachRunningPollers();
assert.strictEqual(el('script-logs').innerText,M);
assert.strictEqual(el('script-logs').title,'');
""")

    def test_older_failed_hydration_still_shows_the_newest_readable_run(self):
        self.run_js(r"""
statuses={script:{running:false,ownership_unconfirmed:false,status:'failed',start_time:100},
          review:{running:false,ownership_unconfirmed:false,status:'idle',start_time:200}};
ctx.API.get=async path=>{
  if(path==='/api/status'){return statuses;}
  if(path.endsWith('/script')){throw Error('503');}
  if(path.endsWith('/review')){return {running:false,start_time:200,logs:['newer review log']};}
  return {running:false,logs:[]};
};
await ctx.reattachRunningPollers();
assert.strictEqual(el('script-logs').innerText,'newer review log');
assert.strictEqual(el('script-logs').title,'Restored review logs');
""")

    def test_failed_hydration_without_a_timestamp_reports_honestly(self):
        self.run_js(r"""
const M='Earlier log history could not be loaded. Check the connection, then reload.';
// Absent start_time is "unknown", not "never ran": report the failure.
statuses={script:{running:false,ownership_unconfirmed:false,status:'failed'},
          review:{running:false,ownership_unconfirmed:false,status:'failed'}};
ctx.API.get=async path=>{
  if(path==='/api/status'){return statuses;}
  if(path.endsWith('/review')){throw Error('503');}
  if(path.endsWith('/script')){return {running:false,start_time:100,logs:['older script log']};}
  return {running:false,logs:[]};
};
await ctx.reattachRunningPollers();
assert.strictEqual(el('script-logs').innerText,M);
""")

    def test_failed_never_run_task_cannot_outrank_an_older_readable_log(self):
        self.run_js(r"""
// Present null + idle status => no run since boot, so it cannot outrank a
// readable older log (A1).
statuses={review:{running:false,ownership_unconfirmed:false,status:'idle',start_time:null},
          script:{running:false,ownership_unconfirmed:false,status:'idle',start_time:100}};
ctx.API.get=async path=>{
  if(path==='/api/status'){return statuses;}
  if(path.endsWith('/review')){throw Error('503');}
  if(path.endsWith('/script')){return {running:false,start_time:100,logs:['older script log']};}
  return {running:false,logs:[]};
};
await ctx.reattachRunningPollers();
assert.strictEqual(el('script-logs').innerText,'older script log');
assert.strictEqual(el('script-logs').title,'Restored script logs');
""")

    def test_never_run_failure_does_not_hide_a_newer_readable_log(self):
        self.run_js(r"""
// A2: the newest readable log succeeded; an unrelated never-run task's fetch
// fails. The readable log and its tooltip must stay exactly as base.
statuses={script:{running:false,ownership_unconfirmed:false,status:'idle',start_time:300},
          review:{running:false,ownership_unconfirmed:false,status:'idle',start_time:100},
          cast_list:{running:false,ownership_unconfirmed:false,status:'idle',start_time:null}};
ctx.API.get=async path=>{
  if(path==='/api/status'){return statuses;}
  if(path.endsWith('/cast_list')){throw Error('503');}
  if(path.endsWith('/script')){return {running:false,start_time:300,logs:['newest script log']};}
  if(path.endsWith('/review')){return {running:false,start_time:100,logs:['older review log']};}
  return {running:false,start_time:null,logs:[]};
};
await ctx.reattachRunningPollers();
assert.strictEqual(el('script-logs').innerText,'newest script log');
assert.strictEqual(el('script-logs').title,'Restored script logs');
""")

    def test_never_run_failure_alone_writes_no_line(self):
        self.run_js(r"""
// Present null + idle status with no readable log and no other failure: the
// task never ran, so there is nothing to report.
statuses={review:{running:false,ownership_unconfirmed:false,status:'idle',start_time:null}};
ctx.API.get=async path=>{
  if(path==='/api/status'){return statuses;}
  if(path.endsWith('/review')){throw Error('503');}
  return {running:false,start_time:null,logs:[]};
};
await ctx.reattachRunningPollers();
assert.strictEqual(el('script-logs').innerText,'');
assert.strictEqual(el('script-logs').children.length,0);
assert.strictEqual(el('script-logs').title,'');
""")

    def test_null_start_time_with_non_idle_status_is_unknown(self):
        self.run_js(r"""
const M='Earlier log history could not be loaded. Check the connection, then reload.';
// Present null but status is not idle => unknown, report honestly.
statuses={review:{running:false,ownership_unconfirmed:false,status:'failed',start_time:null},
          script:{running:false,ownership_unconfirmed:false,status:'idle',start_time:100}};
ctx.API.get=async path=>{
  if(path==='/api/status'){return statuses;}
  if(path.endsWith('/review')){throw Error('503');}
  if(path.endsWith('/script')){return {running:false,start_time:100,logs:['older script log']};}
  return {running:false,logs:[]};
};
await ctx.reattachRunningPollers();
assert.strictEqual(el('script-logs').innerText,M);
""")

    def test_equal_start_times_are_not_newer(self):
        self.run_js(r"""
// Ties are ambiguous; keep the readable newest log rather than replace it.
statuses={review:{running:false,ownership_unconfirmed:false,status:'failed',start_time:200},
          script:{running:false,ownership_unconfirmed:false,status:'idle',start_time:200}};
ctx.API.get=async path=>{
  if(path==='/api/status'){return statuses;}
  if(path.endsWith('/review')){throw Error('503');}
  if(path.endsWith('/script')){return {running:false,start_time:200,logs:['readable tie']};}
  return {running:false,logs:[]};
};
await ctx.reattachRunningPollers();
assert.strictEqual(el('script-logs').innerText,'readable tie');
assert.strictEqual(el('script-logs').title,'Restored script logs');
""")

    def test_successful_empty_hydration_does_not_write_the_diagnostic(self):
        self.run_js(r"""
statuses={};
ctx.API.get=async path=>path==='/api/status'?statuses:{running:false,start_time:100,logs:[]};
await ctx.reattachRunningPollers();
assert.strictEqual(el('script-logs').innerText,'');
assert.strictEqual(el('script-logs').children.length,0);
assert.strictEqual(el('script-logs').title,'');
""")

    def test_live_poll_generation_change_during_hydration_keeps_the_live_pane(self):
        self.run_js(r"""
statuses={};ctx._pollGen={};let release;
ctx.API.get=path=>{
  if(path==='/api/status'){return Promise.resolve(statuses);}
  if(path.endsWith('/script')){return new Promise((resolve,reject)=>{release=()=>reject(Error('503'));});}
  return Promise.resolve({running:false,logs:[]});
};
const restore=ctx.reattachRunningPollers();
for(let i=0;i<8;i++){await Promise.resolve();}
ctx._pollGen['logs:script']=1;
el('script-logs').innerText='live output';
release();
await restore;
assert.strictEqual(el('script-logs').innerText,'live output');
""")

    def test_a_renderer_started_later_replaces_the_diagnostic_on_its_first_tick(self):
        self.run_js(r"""
const M='Earlier log history could not be loaded. Check the connection, then reload.';
statuses={};
ctx.API.get=async path=>{if(path==='/api/status'){return statuses;}throw Error('offline');};
await ctx.reattachRunningPollers();
const pane=el('script-logs');
assert.strictEqual(pane.innerText,M);
assert.strictEqual(pane.children.length,1);
vm.runInContext(coreSource.slice(coreSource.indexOf('function getTaskLogUpdate('),coreSource.indexOf('// --- Setup Tab ---')),ctx);
const render=ctx.createTaskLogRenderer(pane);
render({running:true,start_time:7,logs:['live one','live two']});
assert.strictEqual(pane.innerText,'live one\nlive two');
assert.strictEqual(pane.children.length,0);
""")

    def test_every_locale_catalog_carries_the_diagnostic_key(self):
        import json
        from pathlib import Path
        i18n = Path(__file__).resolve().parent.parent / 'static' / 'i18n'
        for name in ('ui.en.json', 'ui.zh-CN.json', 'ui.ja.json', 'ui.es-419.json'):
            data = json.loads((i18n / name).read_text(encoding='utf-8'))
            self.assertIn('core.task.logs-history-failed', data, name)
            self.assertTrue(str(data['core.task.logs-history-failed']).strip(), name)

    def test_live_pane_text_is_not_replaced_when_only_failures_have_no_readable_log(self):
        self.run_js(r"""
statuses={};
ctx.API.get=async path=>{
  if(path==='/api/status'){return statuses;}
  if(path.endsWith('/review')){throw Error('503');}
  return {running:false,logs:[]};
};
el('script-logs').innerText='live line 1\nlive line 2';
await ctx.reattachRunningPollers();
assert.strictEqual(el('script-logs').innerText,'live line 1\nlive line 2');
assert.strictEqual(el('script-logs').children.length,0);
""")

    def test_a_later_failed_newest_run_replaces_an_already_restored_older_log(self):
        self.run_js(r"""
const M='Earlier log history could not be loaded. Check the connection, then reload.';
statuses={review:{running:false,ownership_unconfirmed:false,status:'idle',start_time:100}};
ctx.API.get=async path=>{
  if(path==='/api/status'){return statuses;}
  if(path.endsWith('/review')){return {running:false,start_time:100,logs:['older review log']};}
  return {running:false,logs:[]};
};
await ctx.reattachRunningPollers();
assert.strictEqual(el('script-logs').innerText,'older review log');
statuses={review:{running:false,ownership_unconfirmed:false,status:'failed',start_time:200}};
ctx.API.get=async path=>{
  if(path==='/api/status'){return statuses;}
  if(path.endsWith('/review')){throw Error('503');}
  return {running:false,logs:[]};
};
await ctx.reattachRunningPollers();
assert.strictEqual(el('script-logs').innerText,M);
assert.strictEqual(el('script-logs').title,'');
""")

    def test_successful_empty_hydration_clears_our_earlier_diagnostic(self):
        self.run_js(r"""
const M='Earlier log history could not be loaded. Check the connection, then reload.';
statuses={};
ctx.API.get=async path=>{if(path==='/api/status'){return statuses;}throw Error('offline');};
await ctx.reattachRunningPollers();
assert.strictEqual(el('script-logs').innerText,M);
ctx.API.get=async path=>path==='/api/status'?statuses:{running:false,start_time:100,logs:[]};
await ctx.reattachRunningPollers();
assert.strictEqual(el('script-logs').innerText,'');
assert.strictEqual(el('script-logs').children.length,0);
""")

    def test_locale_repaint_then_empty_success_clears_the_line_in_every_locale(self):
        self.run_js(r"""
const M='Earlier log history could not be loaded. Check the connection, then reload.';
const repaints={en:M,ja:'以前のログ履歴を読み込めませんでした。接続を確認してから再読み込みしてください。',
  'es-419':'No se pudo cargar el historial de registros anterior. Comprueba la conexión y vuelve a cargar.',
  'zh-CN':'无法加载更早的日志历史。请检查连接，然后重新加载。'};
statuses={};
for(const [locale,text] of Object.entries(repaints)){
  ctx.API.get=async path=>{if(path==='/api/status'){return statuses;}throw Error('offline');};
  await ctx.reattachRunningPollers();
  assert.strictEqual(el('script-logs').children.length,1,locale);
  // The data-i18n sweep repaints the existing node in place.
  el('script-logs').children[0].textContent=text;
  assert.strictEqual(el('script-logs').innerText,text,locale);
  ctx.API.get=async path=>path==='/api/status'?statuses:{running:false,start_time:100,logs:[]};
  await ctx.reattachRunningPollers();
  assert.strictEqual(el('script-logs').innerText,'',locale);
  assert.strictEqual(el('script-logs').children.length,0,locale);
  assert.strictEqual(el('script-logs').title,'',locale);
}
""")

    def test_locale_repaint_then_second_failure_keeps_the_line(self):
        self.run_js(r"""
const M='Earlier log history could not be loaded. Check the connection, then reload.';
statuses={};
ctx.API.get=async path=>{if(path==='/api/status'){return statuses;}throw Error('offline');};
await ctx.reattachRunningPollers();
el('script-logs').children[0].textContent='repainted';
assert.strictEqual(el('script-logs').innerText,'repainted');
await ctx.reattachRunningPollers();
assert.strictEqual(el('script-logs').innerText,M);
assert.strictEqual(el('script-logs').children.length,1);
assert.strictEqual(el('script-logs').title,'');
""")

    def test_locale_repaint_then_readable_success_replaces_the_line(self):
        self.run_js(r"""
statuses={};
ctx.API.get=async path=>{if(path==='/api/status'){return statuses;}throw Error('offline');};
await ctx.reattachRunningPollers();
el('script-logs').children[0].textContent='repainted';
ctx.API.get=async path=>{
  if(path==='/api/status'){return statuses;}
  if(path.endsWith('/review')){return {running:false,start_time:200,logs:['readable after repaint']};}
  return {running:false,start_time:0,logs:[]};
};
await ctx.reattachRunningPollers();
assert.strictEqual(el('script-logs').innerText,'readable after repaint');
assert.strictEqual(el('script-logs').title,'Restored review logs');
assert.strictEqual(el('script-logs').children.length,0);
""")

    def test_repainted_line_is_not_confused_with_foreign_text(self):
        self.run_js(r"""
statuses={};
ctx.API.get=async path=>{if(path==='/api/status'){return statuses;}throw Error('offline');};
await ctx.reattachRunningPollers();
assert.strictEqual(el('script-logs').children.length,1);
// Another writer replaces our node with its own text: an empty success must
// keep it, matching the protection for text written by other code.
el('script-logs').innerText='foreign output';
ctx.API.get=async path=>path==='/api/status'?statuses:{running:false,start_time:100,logs:[]};
await ctx.reattachRunningPollers();
assert.strictEqual(el('script-logs').innerText,'foreign output');
""")

    def test_failed_newest_hydration_reports_the_line_even_over_live_text(self):
        self.run_js(r"""
const M='Earlier log history could not be loaded. Check the connection, then reload.';
statuses={review:{running:false,ownership_unconfirmed:false,status:'failed',start_time:200},
          script:{running:false,ownership_unconfirmed:false,status:'idle',start_time:100}};
ctx.API.get=async path=>{
  if(path==='/api/status'){return statuses;}
  if(path.endsWith('/review')){throw Error('503');}
  if(path.endsWith('/script')){return {running:false,start_time:100,logs:['older script log']};}
  return {running:false,logs:[]};
};
el('script-logs').innerText='live text';
await ctx.reattachRunningPollers();
assert.strictEqual(el('script-logs').innerText,M);
assert.strictEqual(el('script-logs').title,'');
""")


class CompletedLogLlmErrorFormattingTests(unittest.TestCase):
    """Reloaded logs and reattached activity sinks translate allowlisted error.llm.* keys."""

    def test_index_loads_core_before_workbench_and_workspace(self):
        from pathlib import Path
        html = (Path(__file__).resolve().parent.parent / 'static/index.html').read_text(encoding='utf-8')
        self.assertLess(html.index('/static/js/app-core.js'), html.index('/static/js/app-workbench.js'))
        self.assertLess(html.index('/static/js/app-workbench.js'), html.index('/static/js/app-workspace.js'))

    def test_reattach_pollers_and_activity_sinks_translate_llm_errors_and_preserve_non_errors(self):
        import subprocess
        from pathlib import Path
        static = Path(__file__).resolve().parent.parent / 'static'
        code = r"""
const assert = require('assert'), fs = require('fs'), path = require('path'), vm = require('vm');
const staticDir = process.argv[1];
const i18n = fs.readFileSync(path.join(staticDir, 'js/app-i18n.js'), 'utf8');
const core = require(path.join(staticDir, '../tests/frontend_source.cjs')).readCoreSource(staticDir);
const wb = fs.readFileSync(path.join(staticDir, 'js/app-workbench.js'), 'utf8');
const slice = (src, a, b) => {
  const i = src.indexOf(a), j = src.indexOf(b, i);
  assert(i >= 0 && j > i, 'missing slice ' + a);
  return src.slice(i, j);
};
const catalogs = {};
for (const loc of ['en', 'es-419']) {
  const raw = JSON.parse(fs.readFileSync(path.join(staticDir, `i18n/ui.${loc}.json`), 'utf8'));
  const messages = {};
  for (const [k, v] of Object.entries(raw)) { if (k !== '_meta') { messages[k] = v; } }
  catalogs[loc] = { meta: raw._meta || {}, messages };
}
function makeEnv(locale, overrideCatalog = null) {
  const elements = {}, toasts = [], cleanups = [], polls = [];
  const el = id => elements[id] || (elements[id] = {
    disabled: false, style: {}, title: '', scrollHeight: 80, clientHeight: 80, scrollTop: 0,
    _text: '', children: [],
    get innerText() { return this.children.length ? this.children.map(c => c.textContent).join('') : this._text; },
    set innerText(v) { this.children = []; this._text = String(v); },
    get textContent() { return this.innerText; },
    set textContent(v) { this.innerText = v; },
    appendChild(c) { this.children.push(c); return c; },
    replaceChildren(...n) { this.children = n; this._text = ''; },
  });
  const ctx = {
    window: null, console, _pollGen: {},
    document: { getElementById: el, createTextNode: text => ({ textContent: String(text) }),
      querySelectorAll: () => [], documentElement: { setAttribute() {} } },
    API: { get: async () => ({}) },
    showToast: (msg, type) => toasts.push([msg, type]),
    showActionError: () => {},
    notifyJobDone: () => {},
    scriptBatchPoller: null,
    releaseTaskStart: () => {},
    claimTaskStart: () => {},
    observeScriptRecoveryRun: () => 42,
    acceptScriptAdmission: () => {},
    getScriptAdmissionByToken: () => observedAdmission,
    registerScriptTerminalCleanup: (token, onTerminal, detach) => cleanups.push({ token, onTerminal, detach }),
    _scriptRecoveryRunToken: 42,
    _startPolling: (key, fetch, options) => { polls.push({ key, fetch, options }); return () => {}; },
    createUiMessageNode: (tag, key, english) => ({ tag, key, english, textContent: english }),
  };
  let observedAdmission = null;
  ctx.window = ctx;
  vm.createContext(ctx);
  vm.runInContext(i18n, ctx);
  if (locale === 'es-419') {
    vm.runInContext(`uiCatalogs.set('es-419', ${JSON.stringify(overrideCatalog || catalogs['es-419'])});`, ctx);
  }
  vm.runInContext(`uiLocale = ${JSON.stringify(locale)};`, ctx);
  vm.runInContext(slice(core, 'function escapeHtml(', '// Parse a numeric input'), ctx);
  vm.runInContext(slice(core, 'function formatServerValues(', 'function getBracketRoleLabels('), ctx);
  vm.runInContext(slice(core, 'function getTaskLogUpdate(', '// --- Setup Tab ---'), ctx);
  vm.runInContext(slice(core, 'function getTaskOwnershipMessage(', 'function renderActivity('), ctx);
  vm.runInContext(slice(wb, '        function reattachTaskActivity(', '        // Init'), ctx);
  return { ctx, el, toasts, cleanups, polls, setObserved: v => { observedAdmission = v; } };
}

(async () => {
  const keys = [
    ['error.llm.auth', 'error.llm.auth'],
    ['error.llm.not_found', 'error.llm.not_found'],
    ['error.llm.unsupported_parameter', 'error.llm.unsupported_parameter'],
    ['error.llm.effort_unsupported', 'error.llm.effort_unsupported'],
    ['error.llm.thinking_disabled', 'error.llm.thinking_disabled'],
    ['error.llm.effort_levels', 'error.llm.effort_unsupported'],
  ];
  const filenameLine = 'Loading book: my_novel_(error.llm.auth).epub';
  for (const [locale, override, expectLoc] of [
    ['es-419', null, 'es-419'],
    ['es-419', { meta: {}, messages: {} }, 'en'],
    ['en', null, 'en'],
  ]) {
    const { ctx, el, toasts, cleanups, polls, setObserved } = makeEnv(locale, override);
    const label = `${locale}:${override ? 'fallback' : 'full'}`;
    for (const [rawKey, msgKey] of keys) {
      const expected = catalogs[expectLoc].messages[msgKey];
      const rawLine = `Error: pass 1 (segment) failed on chunk 1/5: api_error, auth (${rawKey}) (HTTP 401 Unauthorized)`;
      ctx.API.get = async path => {
        if (path === '/api/status') { return { script: { running: false, status: 'failed', start_time: 100 } }; }
        if (path === '/api/status/script') { return { running: false, status: 'failed', start_time: 100, logs: [filenameLine, rawLine] }; }
        return { running: false, logs: [] };
      };
      await ctx.reattachRunningPollers();
      const restored = el('script-logs').innerText;
      const [gotFilename, gotError] = restored.split('\n');
      assert.strictEqual(gotFilename, filenameLine, `${label} ${rawKey} rewrote non-error filename`);
      assert(gotError.includes(expected), `${label} ${rawKey} missing translation in #script-logs`);
      assert(!gotError.includes(`(${rawKey})`), `${label} ${rawKey} leaked raw key in #script-logs`);
    }

    // Batch script logs carry a [N] prefix from _stream_subprocess_to_logs.
    const batchFilename = '[1] Loading book: my_novel_(error.llm.auth).epub';
    const batchAuthLine = '[1] Error: pass 1 (segment) failed on chunk 1/5: api_error, auth (error.llm.auth) (HTTP 401 Unauthorized)';
    const batchLevelsLine = '[12] Error: pass 1 (segment) failed on chunk 3/10: reasoning_effort (error.llm.effort_levels) (HTTP 400 Bad Request)';
    ctx.API.get = async path => {
      if (path === '/api/status') { return { batch_script: { running: false, status: 'failed', start_time: 200 } }; }
      if (path === '/api/status/batch_script') { return { running: false, status: 'failed', start_time: 200, logs: [batchFilename, batchAuthLine, batchLevelsLine] }; }
      return { running: false, logs: [] };
    };
    await ctx.reattachRunningPollers();
    const [gotBatchFile, gotBatchAuth, gotBatchLevels] = el('script-logs').innerText.split('\n');
    assert.strictEqual(gotBatchFile, batchFilename, `${label} batch rewrote non-error filename`);
    assert(gotBatchAuth.includes(catalogs[expectLoc].messages['error.llm.auth']), `${label} batch [1] auth missing translation`);
    assert(!gotBatchAuth.includes('(error.llm.auth)'), `${label} batch [1] auth leaked raw key`);
    assert(gotBatchLevels.includes(catalogs[expectLoc].messages['error.llm.effort_unsupported']), `${label} batch [12] effort missing translation`);
    assert(!gotBatchLevels.includes('(error.llm.effort_levels)'), `${label} batch [12] effort leaked raw key`);

    // All 3 reattachTaskActivity sinks: observed terminal cleanup, onTick, and onDone.
    const authLine = 'Error: pass 1 (segment) failed on chunk 1/5: api_error, auth (error.llm.auth) (HTTP 401 Unauthorized)';
    const authMsg = catalogs[expectLoc].messages['error.llm.auth'];
    // Sink 1 (observed terminal cleanup, line 1774) with statusEl and toast fallback.
    setObserved({ id: 'adm-1', state: 'running' });
    cleanups.length = 0; polls.length = 0; toasts.length = 0;
    ctx.reattachTaskActivity('script', [], 'script-obs-status', null, {
      running: true, task_claim_id: 'a'.repeat(32), script_run_token: 42,
    });
    assert.strictEqual(cleanups.length, 1, label);
    cleanups[0].onTerminal({ running: false, logs: [authLine] });
    assert(el('script-obs-status').textContent.includes(authMsg), `${label} observed statusEl missing translation`);
    assert(!el('script-obs-status').textContent.includes('(error.llm.auth)'), `${label} observed statusEl leaked key`);
    // Observed terminal cleanup without statusEl uses showToast.
    cleanups.length = 0; toasts.length = 0;
    ctx.reattachTaskActivity('script', [], null, null, {
      running: true, task_claim_id: 'b'.repeat(32), script_run_token: 42,
    });
    cleanups[0].onTerminal({ running: false, logs: [authLine] });
    assert(toasts.some(t => t[0].includes(authMsg) && !t[0].includes('(error.llm.auth)')), `${label} observed toast`);
    // Sink 2 (onTick, line 1788) and Sink 3 (onDone, line 1803) with statusEl.
    setObserved(null);
    polls.length = 0;
    ctx.reattachTaskActivity('script', [], 'script-live-status', null, { running: true });
    polls[0].options.onTick({ running: true, logs: [authLine] });
    assert(el('script-live-status').textContent.includes(authMsg), `${label} onTick missing translation`);
    assert(!el('script-live-status').textContent.includes('(error.llm.auth)'), `${label} onTick leaked key`);
    await polls[0].options.onDone({ running: false, logs: [authLine] });
    assert(el('script-live-status').textContent.includes(authMsg), `${label} onDone statusEl missing translation`);
    assert(!el('script-live-status').textContent.includes('(error.llm.auth)'), `${label} onDone statusEl leaked key`);
    polls.length = 0; toasts.length = 0;
    ctx.reattachTaskActivity('voices', [], null, null, { running: true });
    await polls[0].options.onDone({ running: false, logs: [authLine] });
    assert(toasts.some(t => t[0].includes(authMsg) && !t[0].includes('(error.llm.auth)')), `${label} onDone toast`);
    polls.length = 0; toasts.length = 0;
    ctx.reattachTaskActivity('voices', [], 'voices-empty-status', null, { running: true });
    await polls[0].options.onDone({ running: false, logs: [] });
    const emptyExpected = catalogs[expectLoc].messages['core.task.finished-result-unavailable'].replace('{task}', 'voices');
    assert.strictEqual(el('voices-empty-status').textContent, emptyExpected, label);
  }
})().catch(err => { console.error(err); process.exit(1); });
"""
        result = subprocess.run(['node', '-e', code, str(static)], capture_output=True, text=True, timeout=15)
        self.assertEqual(0, result.returncode, result.stdout + result.stderr)
