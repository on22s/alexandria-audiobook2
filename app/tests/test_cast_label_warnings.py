import errno
import json
from pathlib import Path
import subprocess
import unittest
from unittest.mock import patch
from fastapi.testclient import TestClient
from tests import test_voice_library_transactions as transaction_tests
from tests.frontend_source import build_frontend_js_dir

routes = transaction_tests.routes


class CastStorageTests(unittest.TestCase):
    def test_library_writes_and_book_admission_translate_storage_errors(self):
        import core
        import voice_config_store
        import utils
        with transaction_tests.VoiceLibraryTransactionTests().fixture() as (root, api):
            api.add_exception_handler(core.AppError, core.handle_app_error)
            with TestClient(api, raise_server_exceptions=False) as client:
                token = client.post('/api/voice_library/match', json={'name': 'series'}).json()['book_token']
                config = root / 'voices.json'
                library = root / 'library.json'
                before = config.read_bytes(), library.read_bytes()
                mapping = {'cast': 'series', 'mapping': {'Hero': 'hero'}}
                for path, body, lock, writer in (
                        ('casts', {'name': 'new'}, 'file_lock', routes),
                        ('save', {'cast': 'series', 'characters': ['Hero']}, 'ensure_book_state', routes),
                        ('apply', {**mapping, 'book_token': token}, 'ensure_book_state', voice_config_store),
                        ('apply_bulk', {**mapping, 'script_names': ['one']}, 'file_lock', routes),
                        ('match', {'name': 'series'}, 'ensure_book_state', None),
                        ('match_bulk', {'name': 'series', 'script_names': ['one']}, 'ensure_saved_book_state', None)):
                    with self.subTest(path=path, fault='busy'), patch.object(
                            utils if lock == 'file_lock' else routes, lock, side_effect=TimeoutError('private path')):
                        response = client.post('/api/voice_library/' + path, json=body)
                        self.assertEqual(409, response.status_code, response.text)
                        expected = 'error.voice.library_busy' if lock == 'file_lock' else 'error.book.busy'
                        self.assertEqual(expected, response.json()['message_key'])
                        self.assertNotIn('private path', response.text)
                        self.assertEqual(before, (config.read_bytes(), library.read_bytes()))
                    if writer:
                        with self.subTest(path=path, fault='full'), patch.object(
                                writer, 'atomic_json_write', side_effect=OSError(errno.ENOSPC, 'private path')) as write:
                            response = client.post('/api/voice_library/' + path, json=body)
                            self.assertTrue(write.called, response.text)
                            self.assertEqual(507, response.status_code, response.text)
                            self.assertEqual('error.voice.disk_full', response.json()['message_key'])
                            self.assertNotIn('private path', response.text)
                            self.assertEqual(before, (config.read_bytes(), library.read_bytes()))

    def test_bulk_storage_errors_keep_the_successful_book_and_redact_the_other(self):
        with transaction_tests.VoiceLibraryTransactionTests().fixture() as (root, api), \
                TestClient(api, raise_server_exceptions=False) as client:
            apply = routes._apply_cast_to_saved_book
            second = root / 'scripts/two.voice_config.json'
            before = second.read_bytes()
            for error, status, key in ((TimeoutError('private path'), 409, 'error.book.busy'),
                                       (OSError(errno.ENOSPC, 'private path'), 507, 'error.voice.disk_full')):
                def apply_one(name, *args):
                    if name == 'two':
                        raise error
                    return apply(name, *args)
                with self.subTest(key=key), patch.object(routes, '_apply_cast_to_saved_book', apply_one):
                    response = client.post('/api/voice_library/apply_bulk', json={
                        'cast': 'series', 'mapping': {'Hero': 'hero'}, 'script_names': ['one', 'two']})
                    self.assertEqual(200, response.status_code, response.text)
                    self.assertNotIn('private path', response.text)
                    first, failed = response.json()['results']
                    self.assertEqual(['Hero'], first['applied'])
                    self.assertEqual('old', json.loads((root / 'scripts/one.voice_config.json').read_text())['Hero']['voice'])
                    self.assertEqual(before, second.read_bytes())
                    self.assertEqual((0, status, key), (failed['count'], failed['status_code'], failed['message_key']))
                    self.assertTrue(failed['error'])

    def test_full_disk_recording_labels_warns_after_committing_assignment(self):
        for bulk in (False, True):
            with self.subTest(bulk=bulk), transaction_tests.VoiceLibraryTransactionTests().fixture() as (root, api), \
                    TestClient(api, raise_server_exceptions=False) as client:
                body = {'cast': 'series', 'mapping': {'Hero': 'hero'}}
                if bulk:
                    body['script_names'] = ['one']
                else:
                    body['book_token'] = client.post('/api/voice_library/match', json={'name': 'series'}).json()['book_token']
                with patch.object(routes, '_remember_applied_labels', side_effect=OSError(errno.ENOSPC, 'private path')), \
                        self.assertLogs(routes.logger, 'WARNING') as logs:
                    response = client.post('/api/voice_library/apply_bulk' if bulk else '/api/voice_library/apply', json=body)
                self.assertEqual(1, len(logs.records), logs.output)
                self.assertIn('could not record the labels', logs.output[0])
                self.assertEqual(200, response.status_code, response.text)
                self.assertNotIn('private path', response.text)
                self.assertIn('disk is full', response.json()['warnings'][0])
                config = root / ('scripts/one.voice_config.json' if bulk else 'voices.json')
                self.assertEqual('old', json.loads(config.read_text())['Hero']['voice'])


class CastLabelWarningTests(unittest.TestCase):
    def test_secondary_timeout_preserves_committed_single_assignment(self):
        with transaction_tests.VoiceLibraryTransactionTests().fixture() as (root, api), TestClient(api) as client:
            with patch.object(routes, '_remember_applied_labels', side_effect=TimeoutError('busy')), \
                    self.assertLogs(routes.logger, 'WARNING') as logs:
                response = client.post('/api/voice_library/apply', json={
                    'cast': 'series', 'mapping': {'Hero': 'hero'},
                    'book_token': client.post('/api/voice_library/match', json={'name':'series'}).json()['book_token']})
            self.assertEqual(1, len(logs.records), logs.output)
            self.assertIn('voice library lock', logs.output[0])
            self.assertEqual(200, response.status_code)
            body = response.json()
            self.assertEqual('applied', body['status'])
            self.assertEqual(['Hero'], body['applied'])
            self.assertEqual(1, body['count'])
            self.assertEqual([routes.get_cast_label_persistence_warning('series')], body['warnings'])
            self.assertEqual('old', json.loads(Path(routes.VOICE_CONFIG_PATH).read_text())['Hero']['voice'])

    def test_bulk_warns_only_committed_books_and_preserves_errors_and_empty_books(self):
        with transaction_tests.VoiceLibraryTransactionTests().fixture() as (root, api), TestClient(api) as client:
            (root / 'scripts/two.json').write_text(json.dumps([{'speaker': 'Other', 'text': 'Line.'}]))
            empty_before = (root / 'scripts/two.voice_config.json').read_bytes()
            with patch.object(routes, '_remember_applied_labels', side_effect=TimeoutError('busy')):
                response = client.post('/api/voice_library/apply_bulk', json={
                    'cast': 'series', 'mapping': {'Hero': 'hero'},
                    'script_names': ['one', 'two', '../bad']})
            self.assertEqual(200, response.status_code)
            body = response.json()
            warning = routes.get_cast_label_persistence_warning('series')
            self.assertEqual([warning], body['warnings'])
            self.assertEqual([warning], body['results'][0]['warnings'])
            self.assertEqual(1, body['results'][0]['count'])
            self.assertNotIn('warnings', body['results'][1])
            self.assertEqual(0, body['results'][1]['count'])
            self.assertNotIn('warnings', body['results'][2])
            self.assertEqual('Invalid script name', body['results'][2]['error'])
            self.assertEqual(empty_before, (root / 'scripts/two.voice_config.json').read_bytes())
            self.assertEqual('old', json.loads((root / 'scripts/one.voice_config.json').read_text())['Hero']['voice'])

    def test_successful_label_recording_has_no_warning(self):
        with transaction_tests.VoiceLibraryTransactionTests().fixture() as (_root, api), TestClient(api) as client:
            for bulk in (False, True):
                payload = {'cast': 'series', 'mapping': {'Hero': 'hero'}}
                if not bulk:
                    payload['book_token'] = client.post('/api/voice_library/match', json={'name':'series'}).json()['book_token']
                if bulk:
                    payload['script_names'] = ['one', 'two']
                response = client.post('/api/voice_library/apply_bulk' if bulk else '/api/voice_library/apply', json=payload)
                self.assertEqual(200, response.status_code)
                self.assertEqual([], response.json()['warnings'])

    def test_actual_ui_handlers_show_escaped_warnings_and_success_counts(self):
        source = (build_frontend_js_dir() / 'app-core.js')
        script = r'''
const assert = require('assert'), fs = require('fs'), vm = require('vm');
const source = fs.readFileSync(process.argv[1], 'utf8');
const guard = source.slice(source.indexOf('function isCastApplyContextCurrent('), source.indexOf('// Shared by submitCastApply/submitCastApplyBulk'));
const single = source.slice(source.indexOf('function getCastApplyWarningsHtml('), source.indexOf('// --- Apply a cast to multiple saved books'));
const bulk = source.slice(source.indexOf('let castApplyBulkPending ='), source.indexOf('// Identity anchors that take over'));
const panel = {innerHTML:''}; const statuses = []; let refreshes = 0;
let response;
const context = {window:{_selectedCast:'series'},currentBookFilename:'fixture-book',_voiceSaveSnapshot:{book_token:'fixture-token'},document:{getElementById:()=>panel},
    _collectCastApplyMapping:()=>({Hero:'hero'}),
    setCastStatus:value=>statuses.push(value), loadVoices:async()=>{refreshes++;},
    escapeHtml:value=>String(value).replace(/&/g,'&amp;').replace(/</g,'&lt;').replace(/>/g,'&gt;'),
    translateUiMessage:(key,english)=>key==='error.voice.library_busy'?'<Biblioteca ocupada>':english,
    API:{post:async()=>response}};
context.window._castApplyContext={cast:'series',book:'fixture-book',bookToken:'fixture-token'};
context.t=context.t||((key,english,values=Object())=>Object.keys(values).reduce((text,name)=>text.split(String.fromCharCode(123)+name+String.fromCharCode(125)).join(String(values[name])),String(english)));context.formatUiSafetyText=context.formatUiSafetyText||((key,english,values=Object())=>context.t(key,english,values));context.tSafety=context.tSafety||((key,english,values=Object())=>Object.fromEntries([['primary',context.t(key,english,values)],['secondary',null]]));vm.runInNewContext(guard + single + bulk, context);
vm.runInNewContext(source.slice(source.indexOf('function describeApiError('), source.indexOf('function setFieldFeedback(')), context);
(async()=>{
    response = {count:1,warnings:['<script>labels busy</script>']};
    await context.submitCastApply();
    assert(statuses[0].includes('Applied 1 voice'));
    assert(statuses[0].includes('&lt;script&gt;labels busy&lt;/script&gt;'));
    assert(!statuses[0].includes('<script>')); assert.strictEqual(refreshes,1);
    response = {results:[{name:'one',count:1,warnings:['<b>labels busy</b>']},
        {name:'bad',count:0,error:'Invalid script name'},
        {name:'busy',count:0,error:'Library busy',message_key:'error.voice.library_busy'}]};
    await context.submitCastApplyBulk(['one','bad','busy'],'series',()=>true);
    assert(panel.innerHTML.includes('&lt;Biblioteca ocupada&gt;'));
    assert(!panel.innerHTML.includes('Library busy'));
    assert(panel.innerHTML.includes('1 voice applied in total'));
    assert(panel.innerHTML.includes('&lt;b&gt;labels busy&lt;/b&gt;'));
    assert(!panel.innerHTML.includes('<b>')); assert(panel.innerHTML.includes('Invalid script name'));
    response = {count:2,warnings:[]}; await context.submitCastApply();
    assert(statuses.at(-1).includes('Applied 2 voices'));
    assert(!statuses.at(-1).includes('alert-warning')); assert.strictEqual(refreshes,2);
})().catch(error=>{console.error(error);process.exitCode=1;});
'''
        result = subprocess.run(['node', '-e', script, str(source)], capture_output=True, text=True)
        self.assertEqual(0, result.returncode, result.stderr)
