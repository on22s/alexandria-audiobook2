from pathlib import Path
import subprocess
import unittest

from tests.test_ui_help_js import DOM_FIXTURE
from tests.frontend_source import build_frontend_js_dir


class EpubExtractionReportJsTests(unittest.TestCase):
    def test_localized_encoding_warning_alone_and_with_rebuilt_navigation(self):
        source = (build_frontend_js_dir() / 'app-core.js')
        code = DOM_FIXTURE + r'''
const source=fs.readFileSync(process.argv[1],'utf8');
const start=source.indexOf('function renderEpubExtractionReport(');
vm.runInContext(source.slice(start,source.indexOf('window.renderEpubExtractionReport =',start)),context);
const key='script.upload.ambiguous-navigation';
for(const locale of ['en','zh-CN','ja','es-419']){
    const catalog=JSON.parse(fs.readFileSync(require('path').join(process.argv[2],'ui.'+locale+'.json'),'utf8'));
    assert.ok(catalog[key],locale);
    assert.ok(catalog['script.upload.missing-nav-target'].includes('{href}'),locale);
    assert.ok(catalog['error.upload.epub_corrupt'],locale);
    context.t=(id,english,values)=>catalog[id].replace('{members}',values?.members);
    const warning=context.getReadaloudWarning({readaloud_warning_key:key,readaloud_warning:'Fallback'});
    assert.equal(warning,catalog[key]);
    const prior='script.upload.rebuilt-nav';
    const both=context.getReadaloudWarning({readaloud_warning_key:prior,readaloud_warning_values:{members:'nav.xhtml'},
        readaloud_warning:'Fallback',ambiguous_navigation_encoding:true});
    assert.equal(both,catalog[prior].replace('{members}','nav.xhtml')+' '+catalog[key]);
    // The older reader of HTML chapters: one sentence in this language, after any other.
    context.t=(id,english,values)=>catalog[id].replace(/\{(\w+)\}/g,(all,name)=>values[name]);
    const reader={count:3,resource:'ch1.html',command:''};
    const older=context.getReadaloudWarning({readaloud_warning:'Fallback',html_reader_warning:reader});
    assert.ok(older.includes('3')&&older.includes('ch1.html')&&!older.includes('Fallback')&&!older.includes('{'),older);
    const missing=context.getReadaloudWarning({readaloud_warning:'Fallback',readaloud_warning_key:key,
        html_reader_warning:{...reader,command:'pip install x'}});
    assert.ok(missing.startsWith(catalog[key]+' ')&&missing.includes('pip install x')&&!missing.includes('Fallback'),missing);
}
'''
        result = subprocess.run(['node', '-e', code, str(source), str(Path(__file__).resolve().parent.parent / 'static/i18n')], capture_output=True, text=True, timeout=15)
        self.assertEqual(0, result.returncode, result.stderr)

    def test_real_upload_handler_fences_reports_and_uses_text_only(self):
        source = (build_frontend_js_dir() / 'app-core.js')
        markup = (Path(__file__).resolve().parent.parent / 'static/index.html').read_text(encoding='utf-8')
        for element_id in ('epub-extraction-report-enabled', 'epub-extraction-report-panel', 'epub-extraction-report-json'):
            self.assertIn(f'id="{element_id}"', markup)
        code = DOM_FIXTURE + r'''
const source=fs.readFileSync(process.argv[1],'utf8');
for(const id of ['file-upload','upload-status','epub-extraction-report-enabled','epub-extraction-report-panel','epub-extraction-report-json','existing-upload-select','cast-list-panel']){body.appendChild(new Element('div',{id}));}
const preview=document.getElementById('epub-extraction-report-json');
Object.defineProperty(preview,'innerHTML',{set(){throw Error('HTML sink');}});
context.ensureCastListEditsDiscardable=async()=>true;
context.enqueueBookSelection=async(request,action)=>action();
vm.runInContext(source.slice(source.indexOf('function escapeHtml('),source.indexOf('function getInlineStringArgument(')),context);
context.getActionErrorMessage=()=> 'Upload failed';
context.clearCastListEditor=()=>{};context.loadCastList=async()=>{};context.loadExistingScriptUploads=async()=>{};
context.window._bookSelectionEpoch=0;
const pending=[];context.API={upload:(file,options)=>new Promise((resolve,reject)=>pending.push({file,options,resolve,reject}))};
let start=source.indexOf('function renderEpubExtractionReport('),end=source.indexOf('window.renderEpubExtractionReport = renderEpubExtractionReport;',start);
vm.runInContext(source.slice(start,end)+'window.renderEpubExtractionReport = renderEpubExtractionReport;',context);
start=source.indexOf('function applyCurrentBookFilename(');end=source.indexOf('function enqueueBookSelection(',start);
vm.runInContext("let currentBookFilename='';"+source.slice(start,end),context);
start=source.indexOf("document.getElementById('file-upload').addEventListener('change', async () => {");
end=source.indexOf('// Generate resumes saved progress',start);
vm.runInContext(source.slice(start,end),context);
const file=document.getElementById('file-upload'),enabled=document.getElementById('epub-extraction-report-enabled'),panel=document.getElementById('epub-extraction-report-panel');
const listener=file.listeners.change[0];
const settle=()=>new Promise(resolve=>setImmediate(resolve));
(async()=>{
enabled.checked=true;file.files=[{name:'first.epub'}];const first=listener();await settle();
assert.equal(pending[0].options.includeExtractionReport,true);
const report={source_sha256:'a'.repeat(64),extracted_text_sha256:'b'.repeat(64),rows:[{label:'<img src=x onerror=boom>'}]};
pending[0].resolve({stored_filename:'first.txt',extraction_report:report});await first;
assert.equal(panel.hidden,false);assert.deepEqual(JSON.parse(preview.textContent),report);assert.equal(panel.open,false);
context.ensureCastListEditsDiscardable=async()=>false;file.files=[{name:'declined.epub'}];await listener();
assert.equal(panel.hidden,false);assert.deepEqual(JSON.parse(preview.textContent),report);assert.equal(pending.length,1);
context.ensureCastListEditsDiscardable=async()=>true;
context.applyCurrentBookFilename('other.json');assert.equal(panel.hidden,true);assert.equal(preview.textContent,'');
file.files=[{name:'old.epub'}];const old=listener();await settle();
file.files=[{name:'new.epub'}];const newer=listener();await settle();
pending[2].resolve({stored_filename:'new.txt',extraction_report:{source_sha256:'new'}});await newer;
pending[1].resolve({stored_filename:'old.txt',extraction_report:{source_sha256:'old'}});await old;
assert.equal(JSON.parse(preview.textContent).source_sha256,'new');
file.files=[{name:'bad.epub'}];const bad=listener();await settle();assert.equal(panel.hidden,true);
pending[3].reject(Error('failure'));await bad;assert.equal(preview.textContent,'');
file.files=[{name:'plain.txt'}];const plain=listener();await settle();assert.equal(pending[4].options.includeExtractionReport,false);
pending[4].resolve({stored_filename:'plain.txt'});await plain;assert.equal(panel.hidden,true);
file.files=[{name:'off.epub'}];enabled.checked=false;const off=listener();await settle();assert.equal(pending[5].options.includeExtractionReport,false);
const translate=context.t;
context.t=(key,english,values)=>key==='script.upload.unsafe-member'?'Aviso '+values.member:translate(key,english,values);
const member='OPS/./<b>unsafe</b>&.css';
pending[5].resolve({stored_filename:'off.txt',readaloud_warning:'Unsafe '+member,
    readaloud_warning_key:'script.upload.unsafe-member',readaloud_warning_values:{member}});
await off;assert.equal(panel.hidden,true);
const status=document.getElementById('upload-status').innerHTML;
assert.ok(status.includes('Aviso OPS/./&lt;b&gt;unsafe&lt;/b&gt;&amp;.css'),status);
assert.ok(!status.includes('<b>'),status);
context.t=(key,english,values)=>key==='script.upload.skipped-navigation'?'Omitido '+values.members:translate(key,english,values);
file.files=[{name:'skip.epub'}];const skip=listener();await settle();
pending[6].resolve({stored_filename:'skip.txt',readaloud_warning:'Skipped '+member,
    readaloud_warning_key:'script.upload.skipped-navigation',readaloud_warning_values:{members:member}});
await skip;
assert.ok(document.getElementById('upload-status').innerHTML.includes('Omitido OPS/./&lt;b&gt;unsafe&lt;/b&gt;&amp;.css'));
context.t=(key,english,values)=>key==='script.upload.rebuilt-nav'?'Reconstruido '+values.members:translate(key,english,values);
file.files=[{name:'bad-nav.epub'}];const rebuilt=listener();await settle();
pending[7].resolve({stored_filename:'rebuilt.txt',readaloud_warning:'Rebuilt '+member,
    readaloud_warning_key:'script.upload.rebuilt-nav',readaloud_warning_values:{members:member}});
await rebuilt;
assert.ok(document.getElementById('upload-status').innerHTML.includes('Reconstruido OPS/./&lt;b&gt;unsafe&lt;/b&gt;&amp;.css'));
context.t=(key,english,values)=>key==='script.upload.missing-nav-target'?'Falta '+values.href:translate(key,english,values);
file.files=[{name:'link.epub'}];const link=listener();await settle();
pending[8].resolve({stored_filename:'link.txt',readaloud_warning:'Missing '+member,
    readaloud_warning_key:'script.upload.missing-nav-target',readaloud_warning_values:{href:member}});
await link;
assert.ok(document.getElementById('upload-status').innerHTML.includes('Falta OPS/./&lt;b&gt;unsafe&lt;/b&gt;&amp;.css'));
})().catch(error=>{console.error(error);process.exitCode=1;});
'''
        result = subprocess.run(['node', '-e', code, str(source), str(Path(__file__).resolve().parent.parent / 'static/i18n')], capture_output=True, text=True, timeout=15)
        self.assertEqual(0, result.returncode, result.stderr)

    def test_api_report_flag_is_explicit_and_does_not_change_batch_default(self):
        source = (build_frontend_js_dir() / 'app-core.js')
        code = r'''
const fs=require('fs'),vm=require('vm'),assert=require('assert');
const source=fs.readFileSync(process.argv[1],'utf8'),requests=[];
const context={FormData:class{append(){}},fetch:async(url,options)=>{requests.push({url,options});return {ok:true,json:async()=>({})};}};
vm.createContext(context);vm.runInContext(source.slice(source.indexOf('const API = {'),source.indexOf('function getTaskLogUpdate('))+'globalThis.API=API;',context);
(async()=>{await context.API.upload({});await context.API.upload({},{selectActive:false});await context.API.upload({},{includeExtractionReport:true});
assert.equal(requests[0].url,'/api/upload?select_active=true');assert.equal(requests[1].url,'/api/upload?select_active=false');
assert.equal(requests[2].url,'/api/upload?select_active=true&include_extraction_report=true');
assert(requests.every(row=>row.options.method==='POST'));})().catch(error=>{console.error(error);process.exitCode=1;});
'''
        result = subprocess.run(['node', '-e', code, str(source), str(Path(__file__).resolve().parent.parent / 'static/i18n')], capture_output=True, text=True, timeout=15)
        self.assertEqual(0, result.returncode, result.stderr)
