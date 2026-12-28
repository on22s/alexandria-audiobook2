"""Native task admission/status exposes export outcomes independent of prose logs."""
from contextlib import contextmanager,ExitStack
import copy
import json
from pathlib import Path
import tempfile
import threading
import unittest
from tests.export_staging_assertions import delivery_names
from unittest.mock import patch
import zipfile
from fastapi import FastAPI
from fastapi.testclient import TestClient
import core
from routers import editor,script
from tests.test_chapter_export import _project
from tests.test_support import HANG_SECONDS
from tests.refactor_patch_helpers import patch_family
from tests.script_router_family import SCRIPT_ROUTER_FAMILY
from tests.refactor_patch_helpers import get_editor_family, patch_family
from tests.refactor_patch_helpers import patch_target


class ExportTaskResultTests(unittest.TestCase):
    @contextmanager
    def fixture(self):
        with tempfile.TemporaryDirectory() as root,ExitStack() as stack:
            states={name:{'running':False,'logs':[],'cancel':False} for name in core.process_state}
            for module in (core, editor):
                stack.enter_context(patch_target(module,'process_state',states));stack.enter_context(patch_target(module,'DATA_DIR',root))
            stack.enter_context(patch_family(SCRIPT_ROUTER_FAMILY,'process_state',states));stack.enter_context(patch_family(SCRIPT_ROUTER_FAMILY,'DATA_DIR',root))
            stack.enter_context(patch.object(core,'_task_claims',{}));stack.enter_context(patch.object(core,'_gpu_leases',{}))
            app=FastAPI();app.include_router(editor.router);app.include_router(script.router)
            with TestClient(app) as client:yield root,states,client

    @contextmanager
    def ready_book_with_undo(self):
        with self.fixture() as (root, states, client):
            root = Path(root)
            manager, rows = _project(root)
            for index, row in enumerate(rows):
                row.update(id=index, uid=f'chunk-{index}', status='done')
            manager.save_chunks(rows)
            script_path = root / 'annotated_script.json'
            script_path.write_text(json.dumps([
                {'speaker': row['speaker'], 'text': row['text']} for row in rows]))
            (root / 'voice_config.json').write_text(json.dumps({
                'NARRATOR': {'ready': True}, 'MIA': {'ready': False}}))
            with patch_family(get_editor_family(), 'project_manager', manager), \
                    patch_family(get_editor_family(), 'SCRIPT_PATH', str(script_path)):
                index = next(index for index, row in enumerate(rows) if row['speaker'] == 'MIA')
                deleted = client.delete(f'/api/chunks/{index}')
                self.assertEqual(200, deleted.status_code, deleted.text)
                receipt = deleted.json()

                def restore():
                    response = client.post('/api/chunks/restore', json={
                        'chunk': receipt['deleted'], 'at_index': index,
                        'undo_token': receipt['undo_token']})
                    self.assertEqual(200, response.status_code, response.text)
                    restored = manager.read_saved_chunk_rows()[index]
                    self.assertEqual(('MIA', 'done', receipt['deleted']['audio_path']),
                                     (restored['speaker'], restored['status'], restored['audio_path']))

                yield root, states, client, restore

    def test_ready_export_refuses_undo_before_reservation(self):
        with self.ready_book_with_undo() as (root, _states, client, restore):
            real_readiness = editor.validate_export_readiness
            async def restore_after_readiness(*args):
                await real_readiness(*args)
                await editor.asyncio.to_thread(restore)

            with patch_family(get_editor_family(), 'validate_export_readiness', restore_after_readiness), \
                    patch_family(get_editor_family(), 'schedule_claimed_background_task') as schedule:
                response = client.post('/api/export_chapters', json={
                    'require_ready': True, 'format': 'wav', 'per_chunk_chapters': True})
            self.assertEqual(409, response.status_code, response.text)
            schedule.assert_not_called()
            self.assertFalse(list((root / 'chapter_exports').glob('*.wav')))

    def test_ready_workers_refuse_undo_after_reservation(self):
        routes = (('/api/merge_m4b', 'm4b_export', {}),
                  ('/api/export_chapters', 'chapter_export',
                   {'format': 'wav', 'per_chunk_chapters': True}))
        for route, task, options in routes:
            with self.subTest(route=route), self.ready_book_with_undo() as (root, states, client, restore):
                real_attempt = editor.get_export_quality_attempt
                def restore_before_capture(*args, **kwargs):
                    attempt = real_attempt(*args, **kwargs)
                    restore()
                    return attempt

                with patch_family(get_editor_family(), 'get_export_quality_attempt', restore_before_capture):
                    response = client.post(route, json={'require_ready': True, **options})
                self.assertEqual(200, response.status_code, response.text)
                result = states[task]['result']
                self.assertEqual('failed', result['status'], result)
                self.assertIn('Editor rows changed after export admission', result['message'])
                self.assertFalse((root / 'audiobook.m4b').exists())
                self.assertFalse(list((root / 'chapter_exports').glob('*.wav')))

    def test_ready_chapter_worker_exports_the_unchanged_roster(self):
        with self.ready_book_with_undo() as (root, states, client, _restore):
            response = client.post('/api/export_chapters', json={
                'require_ready': True, 'format': 'wav', 'per_chunk_chapters': True})
            self.assertEqual(200, response.status_code, response.text)
            result = states['chapter_export']['result']
            self.assertEqual('done', result['status'], result)
            self.assertEqual(4, len(list((root / 'chapter_exports').glob('*.wav'))))

    def test_explicit_chapter_selection_binds_the_previewed_roster_without_readiness(self):
        for undo in (True, False):
            with self.subTest(undo=undo), self.ready_book_with_undo() as (root, states, client, restore):
                preview = client.get('/api/export_chapters/preview', params={
                    'format': 'wav', 'per_chunk_chapters': True, 'chapters': 2})
                self.assertEqual(200, preview.status_code, preview.text)
                chapter, = preview.json()['chapters']
                self.assertEqual((3, '[NARRATOR] Chapter 2'), (chapter['number'], chapter['title']))
                real_attempt = editor.get_export_quality_attempt

                def maybe_restore_before_capture(*args, **kwargs):
                    attempt = real_attempt(*args, **kwargs)
                    if undo:
                        restore()
                    return attempt

                with patch_family(get_editor_family(), 'get_export_quality_attempt', maybe_restore_before_capture):
                    response = client.post('/api/export_chapters', json={
                        'format': 'wav', 'per_chunk_chapters': True, 'chapters': [2]})
                self.assertEqual(200, response.status_code, response.text)
                result = states['chapter_export']['result']
                files = list((root / 'chapter_exports').glob('*.wav'))
                if undo:
                    self.assertEqual('failed', result['status'], result)
                    self.assertIn('Editor rows changed after export admission', result['message'])
                    self.assertEqual([], files)
                else:
                    self.assertEqual('done', result['status'], result)
                    self.assertEqual([chapter['file']], [path.name for path in files])

    def test_native_http_success_failure_exception_and_cancellation_have_results(self):
        cases=[(True,'No complete keyword','done'),(False,'Export complete: deliberately misleading','failed'),(False,'Export cancelled','cancelled'),(RuntimeError('<script>encoding error<script>'),None,'failed')]
        with self.fixture() as (_,states,client):
            for task,route,method in [('audacity_export','/api/export_audacity','export_audacity'),('m4b_export','/api/merge_m4b','merge_m4b'),('chapter_export','/api/export_chapters','export_chapters')]:
                for success,message,status in cases:
                    with self.subTest(task=task,status=status),patch.object(editor.project_manager,method,**({'side_effect':success} if isinstance(success,Exception) else {'return_value':(success,message)})):
                        states[task]['result']={'status':'done','message':'prior run'}
                        response=client.post(route,json={});self.assertEqual(200,response.status_code,response.text)
                        fetched=client.get('/api/status/'+task);self.assertEqual(200,fetched.status_code,fetched.text)
                        data=fetched.json();self.assertFalse(data['running']);self.assertEqual({'status':status,'message':str(success) if isinstance(success,Exception) else message},data.get('result'))
                        self.assertTrue(data['logs']);self.assertFalse(core._task_claims)

    def test_m4b_http_request_cannot_select_an_external_cover(self):
        import subprocess
        from PIL import Image

        with self.fixture() as (root, states, client), tempfile.TemporaryDirectory() as external:
            outside = Path(external) / 'private.jpg'
            Image.new('RGB', (96, 80), 'red').save(outside)
            before = outside.read_bytes()
            pm, chunks = _project(root)
            cover = Path(root) / 'm4b_cover.jpg'
            with patch_family(get_editor_family(), 'project_manager', pm), patch.object(pm, 'load_chunks', return_value=chunks):
                for uploaded in (False, True):
                    with self.subTest(uploaded=uploaded):
                        if uploaded:
                            Image.new('RGB', (32, 24), 'blue').save(cover)
                        response = client.post('/api/merge_m4b', json={
                            'cover_path': str(outside), 'metadata': {'cover_path': str(outside)}})
                        self.assertEqual(200, response.status_code, response.text)
                        self.assertEqual('done', states['m4b_export']['result']['status'])
                        probe = subprocess.run(['ffprobe', '-v', 'error', '-show_streams', '-of', 'json',
                                                str(Path(root) / 'audiobook.m4b')],
                                               capture_output=True, text=True, check=True, timeout=10)
                        pictures = [row for row in json.loads(probe.stdout)['streams']
                                    if row.get('disposition', {}).get('attached_pic')]
                        self.assertEqual(1 if uploaded else 0, len(pictures))
                        if uploaded:
                            self.assertEqual((32, 24), (pictures[0]['width'], pictures[0]['height']))
                        self.assertEqual(before, outside.read_bytes())

    def test_held_native_worker_clears_prior_result_and_duplicate_does_not_reset_it(self):
        with self.fixture() as (_,states,client):
            entered=threading.Event();release=threading.Event();responses=[]
            def held():entered.set();self.assertTrue(release.wait(3));return True,'native success'
            def request():responses.append(client.post('/api/merge_m4b',json={}))
            states['m4b_export']['result']={'status':'done','message':'old output'}
            with patch.object(editor.project_manager,'merge_m4b',side_effect=lambda **kw:held()):
                worker=threading.Thread(target=request);worker.start()
                try:
                    self.assertTrue(entered.wait(2));live=client.get('/api/status/m4b_export').json();self.assertTrue(live['running']);self.assertIsNone(live['result'])
                    before=copy.deepcopy(states['m4b_export']);duplicate=client.post('/api/merge_m4b',json={});self.assertEqual(400,duplicate.status_code);self.assertEqual(before,states['m4b_export'])
                finally:release.set();worker.join(timeout=3)
                self.assertFalse(worker.is_alive());self.assertEqual(200,responses[0].status_code)
                self.assertEqual({'status':'done','message':'native success'},client.get('/api/status/m4b_export').json()['result'])

    def test_native_cancel_reaches_real_chapter_export_and_preserves_prior_files(self):
        with self.fixture() as (root,states,client):
            pm,chunks=_project(root);out=Path(root,'chapter_exports');out.mkdir();prior=out/'prior.wav';prior.write_bytes(Path(root,'voicelines','c0.wav').read_bytes());before=prior.read_bytes()
            entered=threading.Event();release=threading.Event();responses=[];load=pm._load_chunks_with_audio
            def held_load(**kw):entered.set();self.assertTrue(release.wait(3));return load(**kw)
            def request():responses.append(client.post('/api/export_chapters',json={'format':'wav'}))
            with patch_family(get_editor_family(),'project_manager',pm),patch.object(pm,'load_chunks',return_value=chunks),patch.object(pm,'_load_chunks_with_audio',side_effect=held_load):
                worker=threading.Thread(target=request);worker.start()
                try:
                    self.assertTrue(entered.wait(HANG_SECONDS), 'the export never started to load the chunks');self.assertEqual(200,client.post('/api/export_chapters/cancel').status_code)
                finally:release.set();worker.join(timeout=3)
                self.assertFalse(worker.is_alive());self.assertEqual(200,responses[0].status_code)
                state=client.get('/api/status/chapter_export').json();self.assertEqual({'status':'cancelled','message':'Export cancelled'},state['result']);self.assertFalse(state['running']);self.assertFalse(state['cancel']);self.assertEqual(before,prior.read_bytes());self.assertEqual({prior.name},delivery_names(self,out))

    def test_real_audacity_archive_and_chapter_pcm_match_native_success_results(self):
        with self.fixture() as (root,states,client):
            pm,chunks=_project(root)
            with patch_family(get_editor_family(),'project_manager',pm),patch.object(pm,'load_chunks',return_value=chunks):
                self.assertEqual(200,client.post('/api/export_audacity').status_code)
                result=client.get('/api/status/audacity_export').json().get('result');self.assertIsNotNone(result);self.assertEqual('done',result['status'])
                archive=Path(root,'audacity_export.zip');self.assertTrue(archive.is_file())
                with zipfile.ZipFile(archive) as bundle:self.assertTrue(any(name.endswith('.wav') for name in bundle.namelist()));self.assertIsNone(bundle.testzip())
                self.assertEqual(200,client.post('/api/export_chapters',json={'format':'wav'}).status_code)
                result=client.get('/api/status/chapter_export').json().get('result');self.assertIsNotNone(result);self.assertEqual('done',result['status'])
                manifest=json.loads(Path(root,'chapter_exports','manifest.json').read_text());self.assertTrue(manifest)
                import soundfile as sf
                clips=list(Path(root,'chapter_exports').glob('*.wav'));self.assertTrue(clips)
                for clip in clips:
                    pcm,rate=sf.read(clip);self.assertGreater(len(pcm),0);self.assertGreater(rate,0)
