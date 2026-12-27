// External contracts audited against static/index.html, app-core.js/app-eris-*.js and Python routers.
// Required IDs are present in the ordered classic-script page; dynamic IDs stay nullable.
interface HTMLElement { _reportListRequest?: object; _listRequest?: object }
interface Document {
 getElementById(id: 'btn-report-explain' | 'btn-report-explanation-cancel' | 'btn-benchmark-start' | 'btn-benchmark-cancel'): HTMLButtonElement;
 getElementById(id: 'benchmark-manifest'): HTMLTextAreaElement;
 getElementById(id: 'report-view-title' | 'report-view-content' | 'benchmark-output'): HTMLElement;
 querySelectorAll(selectors: '#reports-list .report-list-item'): NodeListOf<HTMLElement>;
}
type RunStatus = 'running' | 'completed' | 'failed' | 'interrupted' | 'cancelled';
interface ReportRow { filename: string; can_explain: boolean; mtime: number; type: string }
interface Checkpoint {book:string; total_batches:number; completed_batches:number; failed_batches?: number[]; batches_skipped_vram?:number; entries_done:number; resume_from_batch:number; mtime:number}
interface Checkpoints {checkpoints:Checkpoint[]; live: null | {bidirectional:boolean; current_pass:string|null; tasks:{name:string|null; status:string|null}[]}}
interface ExplanationStatus {run_id:string|null; running:boolean; status:'idle'|'pending'|'running'|'done'|'failed'|'cancelled'; error:string|null}
interface BenchmarkStatus {running:boolean; status:string; ownership_unconfirmed?:boolean; tasks?:{status:string}[]; logs?:string[]}
interface RunRow {started_at:string|null; finished_at:string|null; task:string; status:RunStatus; error:string|null}
type Manifest = Record<string, unknown>;
type ApiRequestOptions = {timeoutMs?:number|null; timeoutMessage?:string};
interface APIContract {
 get(path:'/api/reports', options?:ApiRequestOptions): Promise<ReportRow[]>;
 get(path:'/api/review/checkpoints', options?:ApiRequestOptions): Promise<Checkpoints>;
 get(path:'/api/status/report_explanation', options?:ApiRequestOptions): Promise<ExplanationStatus>;
 get(path:'/api/status/version', options?:ApiRequestOptions): Promise<{revision:string|null;short_revision:string|null;branch:string|null;revision_source:string}>;
 get(path:'/api/runs?limit=50', options?:ApiRequestOptions):Promise<{runs:RunRow[]}>;
 get(path:'/api/benchmark/status', options?:ApiRequestOptions):Promise<BenchmarkStatus>;
 post(path:`/api/reports/${string}/explain`, body:Record<string,never>, options?:ApiRequestOptions):Promise<{run_id:string;status:'started';filename:string}>;
 post(path:'/api/reports/explanation/cancel',body:{run_id:string}, options?:ApiRequestOptions):Promise<{status:'cancel_requested'}>;
 post(path:'/api/benchmark/preflight',body:{manifest:Manifest}, options?:ApiRequestOptions):Promise<{preflight_id:string}>;
 post(path:'/api/benchmark/start',body:{manifest:Manifest;preflight_id:string}, options?:ApiRequestOptions):Promise<unknown>;
 post(path:'/api/benchmark/cancel',body:Record<string,never>, options?:ApiRequestOptions):Promise<unknown>;
}
declare const API:APIContract;
declare const marked:{parse(markdown:string):string};
declare const DOMPurify:{sanitize(html:string):string};
declare function escapeHtml(text:string):string;
// UI translation (app-i18n.js): English is always passed and is the fallback.
declare function t(key:string, english:string, values?:Record<string, string|number>):string;
declare function formatUiSafetyText(key:string, english:string, values?:Record<string, string|number>):string;
declare function tSafety(key:string, english:string, values?:Record<string, string|number>):{primary:string; secondary:string|null};
declare function renderUiSafety(target:Element, key:string, english:string, values?:Record<string, string|number>):void;
declare function getIntlUiLocale():string;
declare function getActionErrorMessage(label:string,error:unknown,help:string):string;
declare function getTaskOwnershipMessage(state:{logs?:string[]}):string;
declare function showActionError(label:string,error:unknown,help:string,type?:string):void;
declare function confirmIfRemote(label:string):Promise<boolean>;
declare function showToast(text:string,kind:'warning'|'success'):void;
declare function restoreTab():void;
declare function taskStatusLabel(status:string):string;
declare function _startPolling<T>(key:string, fetchFn:()=>Promise<T>,options:{intervalMs?:number;immediate?:boolean;pauseWhenHidden?:boolean;displayLabel?:string|null;doneCheck:(data:T)=>boolean;onTick?:(data:T)=>unknown;onDone?:(data:T)=>unknown}):()=>void;
