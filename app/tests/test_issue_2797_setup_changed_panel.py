"""The recovery Setup-change refusal: its own Script tab state, in the UI language (#2797, #2798).

Synthetic text and a stub model only. The route cases run the #2760 repro
through the real routes: generate with Step 1 at 50000 characters, cancel
during Step 2, set Step 1 to 3000, then read recovery.

- The 409 keeps its English detail and also carries each changed setting as a
  structured value: the run-spec setting, the catalog key of its Setup label,
  the English label, and the saved and current values.
- The Script tab shows that refusal as a Start over state with Retry hidden,
  not as an unreadable status.
- In Japanese the setting names and values are Japanese, from the real
  catalog. A label key the catalog lacks shows the English label.
- Permanent recovery refusals point to Start over. A busy book can be checked again.
"""
import json
import subprocess
import unittest
from pathlib import Path

from core import AppError
from routers import script
from tests import test_issue_2760_recovery_refusals as recovery_2760
from tests import test_script_recovery_read_feedback_js as feedback
from tests.test_ui_api_error_js import SETUP as API_ERROR_SETUP
from tests.test_ui_help_js import DOM_FIXTURE
import ruijerd_script_recovery_admission
from tests.frontend_source import build_frontend_js_dir

STATIC = Path(__file__).resolve().parent.parent / 'static'
I18N = STATIC / 'i18n'
LOCALES = ('en', 'ja', 'zh-CN', 'es-419')
SETUP_KEY = recovery_2760.SETUP_KEY
STEP_1_CHANGE = {'setting': 'chunk_size', 'label_key': 'setup.strategy.tp-chunk-size.short',
                 'label': 'Step 1: text per request', 'was': '50000', 'now': '3000'}


def run_api_error_js(test, code):
    """Real app-i18n.js and the real describeApiError/API._handleError slices."""
    result = subprocess.run(
        ['node', '-e', DOM_FIXTURE + API_ERROR_SETUP + "\n(async()=>{\n" + code
         + "\n})().catch(error=>{console.error(error);process.exitCode=1;});",
         str(STATIC / 'js' / 'app-i18n.js'), str((build_frontend_js_dir() / 'app-core.js'))],
        capture_output=True, text=True, encoding='utf-8', timeout=30)
    test.assertEqual(0, result.returncode, result.stdout + result.stderr)


def real_catalog_js(locale, drop=()):
    """JS that installs a real catalog file, minus the keys in `drop`."""
    return (f'const realPayload={json.dumps(str(I18N / f"ui.{locale}.json"))};'
            'const {_meta:realMeta,...realMessages}=JSON.parse(fs.readFileSync(realPayload,"utf8"));'
            f'for(const key of {json.dumps(list(drop))}){{delete realMessages[key];}}'
            f'setUiCatalog({json.dumps(locale)},{{meta:realMeta,messages:realMessages}});'
            f'context.applyUiLocale({json.dumps(locale)});')


def refusal_js(body):
    """JS that turns a server body into the error API._handleError throws."""
    return ('const refused=await context.API._handleError({ok:false,status:409,statusText:"Conflict",'
            f'json:async()=>({json.dumps(body, ensure_ascii=False)})}}).then(()=>null,error=>error);'
            'assert(refused && refused.messageKey);')


class SetupChangedRouteTests(recovery_2760.RecoveryCase):
    """The #2797 repro: Step 1 text per request changed after a Cancel."""

    def setUp(self):
        super().setUp()
        self.cancel()
        self.assertEqual(200, self.recovery().status_code)
        self.set_generation(three_pass_chunk_size=3000)

    def refusal(self, response):
        self.assertEqual(409, response.status_code, response.text)
        body = response.json()
        self.assertEqual(SETUP_KEY, body['message_key'])
        return body

    def test_the_409_carries_the_changed_settings_as_structured_values(self):
        for name, call in (('recovery', self.recovery), ('retry', self.retry),
                           ('generate', self.generate)):
            with self.subTest(route=name):
                body = self.refusal(call())
                self.assertEqual({'setup_changes': [STEP_1_CHANGE]}, body.get('data'))
                self.assertEqual({'settings': 'Step 1: text per request (was 50000, now 3000)'},
                                 body['message_values'])
                self.assertEqual('Setup changed after this run started: Step 1: text per request '
                                 '(was 50000, now 3000). Restore those settings to resume, or '
                                 'click Start over. The checkpoint was preserved.', body['detail'])

    def test_the_script_tab_shows_the_start_over_state_with_retry_hidden(self):
        body = self.refusal(self.recovery())
        feedback.ScriptRecoveryReadFeedbackJsTests.run_scenario(self, r'''
reset();
const apiStart = source.indexOf('const API = {');
const handleError = run('(() => {' + source.slice(apiStart, source.indexOf('get: async (url', apiStart))
    + '}; return API._handleError; })()');
getError = await handleError({ok: false, status: 409, statusText: 'Conflict',
    json: async () => (''' + json.dumps(body) + r''')}).then(() => null, error => error);
assert(getError && getError.messageKey);
await context.refreshScriptRecovery();
const panel = element('script-recovery-panel');
assert.strictEqual(element('btn-retry-script').style.display, 'none');
assert.strictEqual(context._scriptRecoveryConfirmed.recoverable, false);
assert.notStrictEqual(panel.style.display, 'none');
assert(panel.innerHTML.includes('Setup changed since this run started'), panel.innerHTML);
assert(panel.innerHTML.includes('Step 1: text per request (was 50000, now 3000)'));
assert(panel.innerHTML.includes("document.getElementById('btn-gen-script-fresh').click()"));
assert(panel.innerHTML.includes('Start over'));
for (const text of ['could not be read', 'Check recovery status', 'does not mean the run is unrecoverable',
                    'Approved cast changed', 'approved cast']) {
    assert(!panel.innerHTML.includes(text), text);
    assert(!toasts.some(toast => String(toast[0]).includes(text)), text);
}
assert(toasts.some(toast => String(toast[0]).includes('Step 1: text per request')));
for (const [messageKey, title] of [
    ['safety.generation.recovery_source_cut', 'Saved chunk boundary splits a phrase'],
    ['script.recovery.cast-changed-detail', 'Approved cast changed'],
]) {
    reset();
    getError = Object.assign(Error('Cannot resume'), {status: 409, messageKey});
    await context.refreshScriptRecovery();
    const refusal = element('script-recovery-panel');
    assert.strictEqual(element('btn-retry-script').style.display, 'none');
    assert(refusal.innerHTML.includes(title), refusal.innerHTML);
    assert(refusal.innerHTML.includes('btn-gen-script-fresh'));
    assert(!refusal.innerHTML.includes('Check recovery status'));
}
''')

    def test_japanese_start_over_panel_and_refused_generate_use_the_route_advice(self):
        body = self.refusal(self.generate())
        feedback.ScriptRecoveryReadFeedbackJsTests.run_scenario(self, r'''
reset();
const dir = require('path').dirname(process.argv[1]);
context.document.querySelectorAll = () => [];
run(fs.readFileSync(require('path').join(dir, 'app-i18n.js'), 'utf8'));
load('function formatServerValues(', 'function setFieldFeedback(');
function setUiCatalog(locale, payload) { run('uiCatalogs').set(locale, payload); }
const apiStart = source.indexOf('const API = {');
context.API._handleError = run('(() => {' + source.slice(apiStart, source.indexOf('get: async (url', apiStart))
    + '}; return API._handleError; })()');
''' + real_catalog_js('ja') + refusal_js(body) + r'''
getError = refused;
await context.refreshScriptRecovery();
const panel = element('script-recovery-panel').innerHTML;
const lines = context.describeApiError(refused);
assert(lines.includes('ステップ 1：リクエストあたりのテキスト量（変更前 50000、現在 3000）'));
assert(lines.endsWith('\n' + refused.message));
assert(panel.includes('<p style="white-space: pre-line">' + context.escapeHtml(lines) + '</p>'), panel);
const gen = element('btn-gen-script');
let generate;
gen.addEventListener = (name, cb) => { generate = cb; };
Object.assign(context, {getLoadedScriptSourceFilename: () => 'book-A', ensureScriptStartConfirmed: async () => true,
    _scriptStartOver: false, _isStripFrontMatterChecked: () => false, _isLiteralSourcePreservingChecked: () => false});
load("document.getElementById('btn-gen-script').addEventListener('click',", '// Pause is SIGSTOP');
for (const failure of [refused,
    Object.assign(Error('Restore cast <A>'), {messageKey: 'script.recovery.cast-changed-detail'}),
    Object.assign(Error('Split <B>'), {messageKey: 'safety.generation.recovery_source_cut'}),
    Error('offline')]) {
    gen.disabled = false;
    context.API.post = async () => { throw failure; };
    await generate();
    await flush();
    const status = element('upload-status').innerHTML;
    if (failure.messageKey) {
        assert(status.startsWith('<span class="text-danger" style="white-space: pre-line">'), status);
        assert(status.endsWith('</i>' + context.escapeHtml(context.describeApiError(failure)) + '</span>'), status);
        assert(!status.includes('<A>') && !status.includes('<B>'));
    } else {
        assert(status.includes('offline') && status.includes(context.t('script.start.unconfirmed',
            'Script generation start was not confirmed')), status);
    }
}
''')

    def test_a_japanese_render_names_the_settings_in_japanese(self):
        body = self.refusal(self.recovery())
        run_api_error_js(self, real_catalog_js('ja') + refusal_js(body) + r'''
const [shown, english] = context.describeApiError(refused).split('\n');
assert.strictEqual(shown, 'この実行の開始後にセットアップが変更されました: '
    + 'ステップ 1：リクエストあたりのテキスト量（変更前 50000、現在 3000）。'
    + '再開するにはこれらの設定を元に戻すか、「最初からやり直す」をクリックしてください。チェックポイントは保持されています。');
assert.strictEqual(english, refused.message);
context.applyUiLocale('en');
assert.strictEqual(context.describeApiError(refused), refused.message);
''')


class SetupChangeFormattingJsTests(unittest.TestCase):
    """formatSetupChanges through describeApiError, on the real catalogs."""

    BODY = {
        'detail': 'Setup changed after this run started: English. Restore those settings to '
                  'resume, or click Start over. The checkpoint was preserved.',
        'message_key': SETUP_KEY, 'message_values': {'settings': 'English'},
        'data': {'setup_changes': [
            STEP_1_CHANGE,
            {'setting': 'quoted_must_be_spoken', 'label_key': 'setup.strategy.tp-quoted-must-be-spoken.label',
             'label': 'Quoted must be Speaker', 'was': True, 'now': False},
            {'setting': 'max_input_tokens', 'label_key': 'setup.limits.llm-max-input-tokens.short',
             'label': 'Input ceiling', 'was': None, 'now': '8000'},
            {'setting': 'model_name', 'label_key': 'setup.llm.llm-model.label', 'label': 'Model Name'},
            {'setting': 'max_tokens', 'label_key': None, 'label': 'max_tokens', 'was': '10000', 'now': '2000'},
        ]}}

    def first_line(self, locale, wanted, *, drop=(), body=None, prefix=False):
        shown = "context.describeApiError(refused).split('\\n')[0]"
        check = (f'assert({shown}.startsWith({json.dumps(wanted, ensure_ascii=False)}), {shown});' if prefix
                 else f'assert.strictEqual({shown}, {json.dumps(wanted, ensure_ascii=False)});')
        run_api_error_js(self, real_catalog_js(locale, drop) + refusal_js(body or self.BODY) + check)

    def test_each_locale_formats_labels_switches_blanks_and_unshown_values(self):
        for locale, wanted in (
                ('ja', 'この実行の開始後にセットアップが変更されました: '
                       'ステップ 1：リクエストあたりのテキスト量（変更前 50000、現在 3000）；'
                       '引用符内は話者でなければならない（変更前 オン、現在 オフ）；'
                       '入力上限（変更前 空欄、現在 8000）；モデル名；'
                       'max_tokens（変更前 10000、現在 2000）。'
                       '再開するにはこれらの設定を元に戻すか、「最初からやり直す」をクリックしてください。'
                       'チェックポイントは保持されています。'),
                ('zh-CN', '此次运行开始后，设置发生了变化：'
                          '步骤 1：每个请求的文本量（原为 50000，现为 3000）；'
                          '引号内容必须是说话人（原为 开启，现为 关闭）；'
                          '输入上限（原为 空，现为 8000）；模型名称；'
                          'max_tokens（原为 10000，现为 2000）。'
                          '请恢复这些设置以继续，或点击“重新开始”。已保留检查点。'),
                ('es-419', 'La configuración cambió después de que comenzó esta ejecución: '
                           'Paso 1: texto por solicitud (antes 50000, ahora 3000); '
                           'Lo entrecomillado debe ser Hablante (antes activado, ahora desactivado); '
                           'Techo de entrada (antes vacío, ahora 8000); Nombre del modelo; '
                           'max_tokens (antes 10000, ahora 2000).')):
            with self.subTest(locale=locale):
                # The es-419 sentence is checked up to the end of the settings.
                self.first_line(locale, wanted, prefix=locale == 'es-419')

    def test_a_label_key_the_catalog_lacks_shows_the_english_label(self):
        body = json.loads(json.dumps(self.BODY))
        body['data']['setup_changes'] = [
            STEP_1_CHANGE, {'setting': 'new_field', 'label_key': 'setup.strategy.tp-new-field.label',
                            'label': 'New field', 'was': '1', 'now': '2'}]
        self.first_line('ja', 'この実行の開始後にセットアップが変更されました: '
                              'Step 1: text per request（変更前 50000、現在 3000）；'
                              'New field（変更前 1、現在 2）。'
                              '再開するにはこれらの設定を元に戻すか、「最初からやり直す」をクリックしてください。'
                              'チェックポイントは保持されています。',
                        drop=['setup.strategy.tp-chunk-size.short'], body=body)

    def test_malformed_entries_and_missing_settings_do_not_override_the_refusal(self):
        run_api_error_js(self, real_catalog_js('ja') + refusal_js(self.BODY) + r'''
refused.data.setup_changes = [null, {label: 14}, {label_key: 'setup.missing.label', label: 'Keep (optional)'}];
assert(context.describeApiError(refused).includes(': Keep (optional)。'));
refused.messageValues = {};
assert.strictEqual(context.describeApiError(refused), refused.message);
''')

    def test_no_named_setting_reads_as_other_run_settings(self):
        body = json.loads(json.dumps(self.BODY))
        body['data']['setup_changes'] = []
        self.first_line('ja', 'この実行の開始後にセットアップが変更されました: その他の実行設定。'
                              '再開するにはこれらの設定を元に戻すか、「最初からやり直す」をクリックしてください。'
                              'チェックポイントは保持されています。', body=body)


class OtherRecoveryRefusalPanelTests(unittest.TestCase):
    def test_a_late_refusal_cannot_replace_an_active_run(self):
        feedback.ScriptRecoveryReadFeedbackJsTests.run_scenario(self, r'''
reset();
const request = deferred();
context.API.get = () => request.promise;
const read = context.refreshScriptRecovery();
context._scriptRecoveryRunActive = true;
element('script-recovery-panel').innerHTML = 'running';
request.reject(Object.assign(Error('old refusal'), {messageKey: 'safety.generation.recovery_setup_changed'}));
await read;
assert.strictEqual(element('script-recovery-panel').innerHTML, 'running');
assert.strictEqual(toasts.length, 0);
assert.strictEqual(context._scriptRecoveryPending, false);
''')

    def test_permanent_refusals_name_the_problem_and_offer_start_over(self):
        for reason in ('identity', 'shape', 'proof', 'destination', 'evidence'):
            key = f'safety.generation.recovery_{reason}_refusal'
            with self.subTest(key=key):
                feedback.ScriptRecoveryReadFeedbackJsTests.run_scenario(self, r'''
reset();
getError = Object.assign(new Error('The recovery artifacts do not belong to the same saved run.'),
    {status: 409, messageKey: ''' + json.dumps(key) + r''', data: {setup_changes: []}});
await context.refreshScriptRecovery();
const panel = element('script-recovery-panel');
assert.strictEqual(element('btn-retry-script').style.display, 'none');
assert(panel.innerHTML.includes('The recovery artifacts do not belong to the same saved run.'), panel.innerHTML);
assert(!panel.innerHTML.includes('Check recovery status'));
assert(!panel.innerHTML.includes('Approved cast changed'));
assert(!panel.innerHTML.includes('Your checkpoint, manifest and cast were preserved'), panel.innerHTML);
assert(!panel.innerHTML.includes('approved cast'), panel.innerHTML);
assert(panel.innerHTML.includes('Start over'));
assert(panel.innerHTML.includes('btn-gen-script-fresh'));
getError = Object.assign(new Error('Book busy'), {status: 409, messageKey: 'error.book.busy'});
await context.refreshScriptRecovery();
assert(panel.innerHTML.includes('Check recovery status'));
assert(!panel.innerHTML.includes('btn-gen-script-fresh'));
''')


class SetupChangeListTests(unittest.TestCase):
    """The server's one setting-to-label list, as structured values."""

    def spec(self, **settings):
        base = {'chunk_size': 3000, 'segmentation': 'auto', 'quoted_must_be_spoken': True,
                'max_input_tokens': None, 'max_tokens': 10000, 'segment_output_ratio': 1.0,
                'model_profile': {'chunk_size': None}}
        return {'model_name': 'model-one', 'settings': dict(base, **settings)}

    def test_server_refusal_has_an_english_fallback_for_an_unnamed_change(self):
        with self.assertRaises(AppError) as raised:
            ruijerd_script_recovery_admission._refuse_recovery_setup_change(self.spec(), self.spec(), field='settings')
        self.assertEqual({'setup_changes': []}, raised.exception.data)
        self.assertEqual({'settings': 'other run settings'}, raised.exception.message_values)
        self.assertIn('started: other run settings.', raised.exception.detail)

    def test_each_change_is_a_label_key_label_and_values(self):
        current = dict(self.spec(chunk_size=50000, quoted_must_be_spoken=False, max_input_tokens=8000,
                                 max_tokens=2000, segment_output_ratio=2.0,
                                 model_profile={'chunk_size': 6000}),
                       model_name='/models/private/model-two.gguf')
        changes = ruijerd_script_recovery_admission.get_setup_changes(self.spec(), current)
        self.assertEqual([
            {'setting': 'model_name', 'label_key': 'setup.llm.llm-model.label', 'label': 'Model Name'},
            {'setting': 'chunk_size', 'label_key': 'setup.strategy.tp-chunk-size.short',
             'label': 'Step 1: text per request', 'was': '3000', 'now': '50000'},
            {'setting': 'quoted_must_be_spoken', 'label_key': 'setup.strategy.tp-quoted-must-be-spoken.label',
             'label': 'Quoted must be Speaker', 'was': True, 'now': False},
            {'setting': 'max_input_tokens', 'label_key': 'setup.limits.llm-max-input-tokens.short',
             'label': 'Input ceiling', 'was': None, 'now': '8000'},
            {'setting': 'max_tokens', 'label_key': None, 'label': 'max_tokens', 'was': '10000', 'now': '2000'},
            {'setting': 'segment_output_ratio', 'label_key': 'setup.strategy.tp-segment-output-ratio.label',
             'label': 'Segment output ratio', 'was': '1.0', 'now': '2.0'},
            {'setting': 'model_profile', 'label_key': None, 'label': 'model_profile'},
        ], changes)
        self.assertNotIn('model-two', json.dumps(changes))
        self.assertEqual(['Model Name', 'Step 1: text per request (was 3000, now 50000)',
                          'Quoted must be Speaker (was on, now off)', 'Input ceiling (was blank, now 8000)',
                          'max_tokens (was 10000, now 2000)', 'Segment output ratio (was 1.0, now 2.0)',
                          'model_profile'],
                         [ruijerd_script_recovery_admission.format_setup_change(change) for change in changes])

    def test_recovery_prints_switches_and_only_one_profile_ceiling(self):
        saved = self.spec(keep_scope='line')
        changed = self.spec(keep_scope='batch', cast_aliases=True, max_tokens=2000, profile_output_ceiling=2000)
        for first, second, values, ceiling in ((saved, changed, 'was off, now on', 'was blank, now 2000'),
                                                (changed, saved, 'was on, now off', 'was 2000, now blank')):
            with self.subTest(values=values):
                self.assertCountEqual([f'Keep batch when only names are refused ({values})',
                                       f'Experimental incremental cast and Step 2 aliases ({values})',
                                       f'Output ceiling ({ceiling})'],
                                      ruijerd_script_recovery_admission.get_changed_setup_settings(first, second))

    def test_independent_max_tokens_change_is_not_hidden_by_a_ceiling_change(self):
        saved = self.spec(max_tokens=4000, profile_output_ceiling=6000)
        current = self.spec(max_tokens=2000, profile_output_ceiling=2000)
        self.assertCountEqual(['max_tokens (was 4000, now 2000)', 'Output ceiling (was 6000, now 2000)'],
                              ruijerd_script_recovery_admission.get_changed_setup_settings(saved, current))
        self.assertCountEqual(['max_tokens (was 2000, now 4000)', 'Output ceiling (was 2000, now 6000)'],
                              ruijerd_script_recovery_admission.get_changed_setup_settings(current, saved))

    def test_recovery_names_changed_brackets_in_english_and_japanese(self):
        current = self.spec(bracket_roles={'square': 'speech', 'angle': 'narration',
                                           'double_angle': 'system', 'lenticular': 'narration'})
        changes = ruijerd_script_recovery_admission.get_setup_changes(self.spec(), current)
        self.assertEqual(['Bracketed paragraphs (was [] Narration (default), 《》 Narration (default), '
                          'now [] Speech, 《》 System voice)'],
                         [ruijerd_script_recovery_admission.format_setup_change(change) for change in changes])
        self.assertEqual('setup.strategy.tp-bracket-roles.label', changes[0]['label_key'])
        run_api_error_js(self, real_catalog_js('en') + 'assert.strictEqual(context.formatSetupChanges('
                         + json.dumps(changes) + '), ' + json.dumps(ruijerd_script_recovery_admission.format_setup_change(changes[0])) + ');')
        run_api_error_js(self, real_catalog_js('ja') + 'const shown=context.formatSetupChanges('
                         + json.dumps(changes) + ');'
                         + 'assert(shown.includes("括弧だけの段落") && shown.includes("[] セリフ")'
                           ' && shown.includes("《》 システムの声"), shown);')
        bad = self.spec(bracket_roles={'square': 'private'})
        self.assertEqual(['Bracketed paragraphs'], ruijerd_script_recovery_admission.get_changed_setup_settings(current, bad))

    def test_every_label_key_resolves_in_every_catalog(self):
        """A renamed Setup field must not leave the list naming a dead key."""
        from review_startup import get_setup_label_key
        from three_pass_generate import GENERATION_SETUP_FIELDS
        elements = {element for _field, element in GENERATION_SETUP_FIELDS.values()}
        elements |= set(ruijerd_script_recovery_admission._SETUP_SETTING_ELEMENTS.values()) | {'llm-model'}
        catalogs = {locale: json.loads((I18N / f'ui.{locale}.json').read_text(encoding='utf-8'))
                    for locale in LOCALES}
        for element in sorted(elements):
            key = get_setup_label_key(element)
            with self.subTest(element=element):
                self.assertIsNotNone(key)
                suffix = 'short' if key.endswith('.short') else 'label'
                self.assertEqual(f'.{element}.{suffix}', key[key.index('.', len('setup.')):])
                for locale, catalog in catalogs.items():
                    self.assertIsInstance(catalog.get(key), str, locale)
                    self.assertNotRegex(catalog[key], r'[(（][^()（）]*[)）]$', locale)


if __name__ == '__main__':
    unittest.main()
