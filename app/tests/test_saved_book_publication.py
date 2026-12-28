"""Saved-book operations publish recoverable artifact sets, without inference."""
import asyncio
import contextlib
import json
import os
from pathlib import Path
import tempfile
import subprocess
import sys
import threading
import unittest
from unittest.mock import patch

import httpx
from fastapi import FastAPI, HTTPException
from fastapi.testclient import TestClient
import book_state_transaction as books
import core
from routers import scripts_library as routes
from tests.test_support import HANG_SECONDS, book_publication_mutations, intercept_book_publications
from tests.refactor_patch_helpers import patch_family
from tests.script_router_family import SCRIPT_ROUTER_FAMILY
from tests.refactor_patch_helpers import get_editor_family, patch_family
from tests.refactor_patch_helpers import patch_target


class SavedBookPublicationTests(unittest.TestCase):
    def test_voice_companion_writes_report_busy_and_full_disk(self):
        import errno
        import hashlib
        from routers import script
        with self.fixture() as (root, api):
            api.include_router(script.router)
            api.add_exception_handler(core.AppError, core.handle_app_error)
            with TestClient(api, raise_server_exceptions=False) as client:
                book = {'name': 'book'}
                client.post('/api/scripts/save', json=book).raise_for_status()
                before = self.artifacts(root)
                active = (root / 'voice_config.json').read_bytes()
                repair = {'expected_sha256': hashlib.sha256(before['book.json']).hexdigest(),
                          'selections': [{'entry_number': 1, 'expected_speaker': 'Alice', 'new_speaker': 'Bob'}]}
                for url, body in (('/api/scripts/save', book), ('/api/scripts/load', book),
                                  ('/api/scripts/book/repair/speakers/apply', repair),
                                  ('/api/scripts/book', None), ('/api/generate_script/snapshot', book)):
                    for error, status, key in ((TimeoutError('private path'), 409, 'error.book.busy'),
                                               (OSError(errno.ENOSPC, 'private path'), 507, 'error.voice.disk_full')):
                        module = script if url.endswith('/snapshot') else routes
                        method = 'ensure_book_state' if status == 409 else 'apply_book_state_locked'
                        if module is script:
                            method = '_snapshot_script_sync'
                        with self.subTest(url=url, key=key), (patch_family(SCRIPT_ROUTER_FAMILY, method, side_effect=error) if module is script else patch.object(module, method, side_effect=error)) as fault:
                            response = client.post(url, json=body) if body else client.delete(url)
                            self.assertTrue(fault.called, response.text)
                            if url.endswith('/load') and status == 409:
                                key = 'safety.book.switch_unconfirmed'
                            self.assertEqual(status, response.status_code, response.text)
                            self.assertEqual(key, response.json().get('message_key'), response.text)
                            self.assertNotIn('private path', response.text)
                            self.assertEqual(before, self.artifacts(root))
                            self.assertEqual(active, (root / 'voice_config.json').read_bytes())

    def test_load_reports_busy_saved_file_as_conflict(self):
        from utils import file_lock
        with self.fixture() as (root, api), TestClient(api) as client:
            ready, release = threading.Event(), threading.Event()
            saved = root / 'scripts' / 'book.json'
            def hold_saved_file():
                with file_lock(saved):
                    ready.set()
                    release.wait(5)
            owner = threading.Thread(target=hold_saved_file)
            owner.start()
            try:
                self.assertTrue(ready.wait(3))
                response = client.post('/api/scripts/load', json={'name': 'book'})
                self.assertEqual(409, response.status_code, response.text)
                self.assertIn('check the current state before retrying', response.json()['detail'])
                self.assertTrue(saved.exists())
                self.assertFalse(core._gpu_lock.locked())
            finally:
                release.set()
                owner.join(5)

    def test_load_reports_busy_saved_book_as_conflict(self):
        with self.fixture() as (root, api), TestClient(api) as client:
            ready, release = threading.Event(), threading.Event()
            def hold_saved():
                with books.ensure_book_state(root / 'scripts'):
                    ready.set()
                    release.wait(5)
            owner = threading.Thread(target=hold_saved)
            owner.start()
            try:
                self.assertTrue(ready.wait(3))
                response = client.post('/api/scripts/load', json={'name': 'book'})
                self.assertEqual(409, response.status_code, response.text)
                self.assertIn('check the current state before retrying', response.json()['detail'])
                self.assertTrue((root / 'scripts' / 'book.json').exists())
                self.assertFalse(core._gpu_lock.locked())
            finally:
                release.set()
                owner.join(5)

    def test_load_reports_busy_book_as_conflict(self):
        with self.fixture() as (root, api), TestClient(api) as client:
            ready, release = threading.Event(), threading.Event()
            def hold_book():
                with books.ensure_book_state(root):
                    ready.set()
                    release.wait(5)
            owner = threading.Thread(target=hold_book)
            owner.start()
            try:
                self.assertTrue(ready.wait(3))
                response = client.post('/api/scripts/load', json={'name': 'book'})
                self.assertEqual(409, response.status_code, response.text)
                self.assertIn('check the current state before retrying', response.json()['detail'])
                self.assertTrue((root / 'scripts' / 'book.json').exists())
            finally:
                release.set()
                owner.join(5)

    def test_chunk_edit_timeout_does_not_claim_no_change(self):
        from routers import editor
        changed = []
        def operation():
            changed.append('published')
            raise TimeoutError('late failure')
        with patch_family(get_editor_family(), 'check_global_gpu_lock'):
            with self.assertRaises(HTTPException) as raised:
                editor._apply_chunk_edit(operation)
        self.assertEqual(['published'], changed)
        self.assertEqual(409, raised.exception.status_code)
        self.assertIn('retry in a moment', raised.exception.detail)
        self.assertFalse(core._gpu_lock.locked())

    def test_chunk_edit_does_not_wait_indefinitely_for_book_under_task_mutex(self):
        from routers import editor
        with self.fixture() as (root, _api), \
             patch_family(get_editor_family(), 'SCRIPT_PATH', str(root / 'annotated_script.json')), \
             patch_family(get_editor_family(), 'check_global_gpu_lock'):
            ready, release, finished = threading.Event(), threading.Event(), threading.Event()
            outcomes = []
            def hold_book():
                with books.ensure_book_state(root):
                    ready.set()
                    release.wait(5)
            def edit():
                try:
                    editor._apply_chunk_edit(editor.apply_chunk_update, 0, {}, 'token', 'uid')
                except HTTPException as error:
                    outcomes.append(error.status_code)
                finally:
                    finished.set()
            owner = threading.Thread(target=hold_book)
            owner.start()
            try:
                self.assertTrue(ready.wait(3))
                worker = threading.Thread(target=edit)
                worker.start()
                self.assertTrue(finished.wait(3), 'chunk edit waited for the held book lock')
                self.assertEqual([409], outcomes)
                self.assertFalse(core._gpu_lock.locked())
            finally:
                release.set()
                owner.join(5)
                if 'worker' in locals():
                    worker.join(5)

    def test_delete_reports_busy_saved_file_without_holding_task_mutex(self):
        from utils import file_lock
        with self.fixture() as (root, api), TestClient(api) as client:
            ready, release = threading.Event(), threading.Event()
            saved = root / 'scripts' / 'book.json'
            def hold_file():
                with file_lock(saved):
                    ready.set()
                    release.wait(5)
            owner = threading.Thread(target=hold_file)
            owner.start()
            try:
                self.assertTrue(ready.wait(3))
                response = client.delete('/api/scripts/book')
                self.assertEqual(409, response.status_code, response.text)
                self.assertTrue(saved.exists())
                self.assertFalse(core._gpu_lock.locked())
            finally:
                release.set()
                owner.join(5)

    def test_saved_mutations_do_not_wait_for_saved_book_lock(self):
        with self.fixture() as (root, _api):
            ready, release, finished = threading.Event(), threading.Event(), threading.Event()
            outcomes = []
            def hold_saved():
                with books.ensure_book_state(root / 'scripts'):
                    ready.set()
                    release.wait(5)
            def delete():
                try:
                    routes._delete_script_sync('book')
                except HTTPException as error:
                    outcomes.append(error.status_code)
                finally:
                    finished.set()
            owner = threading.Thread(target=hold_saved)
            owner.start()
            try:
                self.assertTrue(ready.wait(3))
                worker = threading.Thread(target=delete)
                worker.start()
                self.assertTrue(finished.wait(3), 'delete waited for the saved-book lock')
                self.assertEqual([409], outcomes)
                self.assertTrue((root / 'scripts' / 'book.json').exists())
                self.assertFalse(core._gpu_lock.locked())
            finally:
                release.set()
                owner.join(5)
                if 'worker' in locals():
                    worker.join(5)

    def test_saved_mutation_does_not_relabel_body_timeout_as_admission_error(self):
        with self.fixture():
            with self.assertRaisesRegex(TimeoutError, 'body timeout'):
                with routes._saved_mutation_admission():
                    raise TimeoutError('body timeout')

    def test_saved_mutations_do_not_wait_for_book_while_holding_task_mutex(self):
        with self.fixture() as (root, _api):
            ready = threading.Event()
            release = threading.Event()
            finished = threading.Event()
            outcomes = []
            def hold_book():
                with books.ensure_book_state(root):
                    ready.set()
                    release.wait(HANG_SECONDS)
            def delete():
                try:
                    operations = (lambda: routes._delete_script_sync('book'),
                                  lambda: routes._apply_deterministic_repair_sync('book', None),
                                  lambda: routes._apply_speaker_repair_sync('book', None),
                                  lambda: routes._apply_content_repair_sync('book', None))
                    for operation in operations:
                        try:
                            operation()
                        except HTTPException as error:
                            outcomes.append(error.status_code)
                finally:
                    finished.set()
            owner = threading.Thread(target=hold_book)
            owner.start()
            try:
                self.assertTrue(ready.wait(3))
                worker = threading.Thread(target=delete)
                worker.start()
                self.assertTrue(finished.wait(HANG_SECONDS), 'delete waited for the held book lock')
                self.assertEqual([409, 409, 409, 409], outcomes)
                self.assertTrue((root / 'scripts' / 'book.json').exists())
                self.assertFalse(core._gpu_lock.locked())
            finally:
                release.set()
                owner.join(5)
                if 'worker' in locals():
                    worker.join(5)

    def test_invalid_active_script_is_422_before_binding_identity_parsing(self):
        with self.fixture() as (root, api), TestClient(api) as client:
            before = self.artifacts(root)
            (root / 'annotated_script.json').write_bytes(b'not-json')
            (root / routes.BINDING_NAME).write_bytes(b'not-a-binding')
            state = json.loads((root / 'state.json').read_text())
            state['script_binding_required'] = True
            (root / 'state.json').write_text(json.dumps(state))
            active_paths = [root / 'annotated_script.json', root / routes.BINDING_NAME, root / 'state.json']
            active_before = {path: path.read_bytes() for path in active_paths}
            response = client.post('/api/scripts/save', json={'name': 'invalid'})
            self.assertEqual(422, response.status_code, response.text)
            self.assertIn('Active script contains malformed JSON', response.json()['detail'])
            self.assertEqual(before, self.artifacts(root))
            self.assertEqual(active_before, {path: path.read_bytes() for path in active_paths})

    def test_saved_listing_refuses_pending_parent_book_transaction(self):
        with self.fixture() as (root, api), TestClient(api) as client:
            journal = root / books.JOURNAL
            journal.write_bytes(b'pending parent transaction')
            response = client.get('/api/scripts')
            self.assertEqual(409, response.status_code, response.text)
            self.assertEqual(b'pending parent transaction', journal.read_bytes())
            journal.unlink()
            self.assertEqual(200, client.get('/api/scripts').status_code)

    @contextlib.contextmanager
    def fixture(self, voices=True):
        with tempfile.TemporaryDirectory() as tmp,contextlib.ExitStack() as stack:
            root=Path(tmp);saved=root/'scripts';saved.mkdir();uploads=root/'uploads';uploads.mkdir()
            script=root/'annotated_script.json';config=root/'voice_config.json'
            script.write_text('[{"speaker":"Alice","text":"Alice arrived.","instruct":"Read"}]')
            if voices:config.write_text('{"Alice":{"voice":"new voice"}}')
            (root/'state.json').write_text('{"active_book_id":"new-book"}')
            (uploads/'source.txt').write_text('Alice arrived.')
            (saved/'book.json').write_text('[{"speaker":"Old","text":"Old book."}]')
            for path in routes._get_saved_book_companions(str(saved/'book.json')):
                if path.endswith('.selection_binding.json'):
                    continue  # This fixture represents a pre-binding saved book.
                Path(path).write_bytes(b'old companion bytes')
            for module in (routes, core):
                for key, value in (('DATA_DIR', root), ('SCRIPTS_DIR', saved), ('SCRIPT_PATH', script),
                                   ('VOICE_CONFIG_PATH', config), ('UPLOADS_DIR', uploads)):
                    stack.enter_context(patch_target(module, key, str(value)))
            stack.enter_context(patch.object(routes,'process_state',{}))
            api=FastAPI();api.include_router(routes.router)
            @api.get('/ping')
            async def ping():return {'alive':True}
            yield root,api

    def artifacts(self,root):
        return {p.name:p.read_bytes() for p in (root/'scripts').iterdir()
                if p.is_file() and not p.name.endswith('.lock')}

    def test_save_replaces_complete_family_and_removes_stale_voice_and_checkpoints(self):
        for voices in (False,True):
            with self.subTest(voices=voices),self.fixture(voices) as (root,api),TestClient(api) as client:
                active=(root/'annotated_script.json').read_bytes()
                response=client.post('/api/scripts/save',json={'name':'book'})
                self.assertEqual(200,response.status_code,response.text)
                expected={'book.json':active,'book.meta.json':b'{"book_id": "new-book"}'}
                if voices:expected['book.voice_config.json']=(root/'voice_config.json').read_bytes()
                self.assertEqual(expected,self.artifacts(root))
                self.assertEqual(active,(root/'annotated_script.json').read_bytes())
                self.assertEqual(['book'],[r['name'] for r in client.get('/api/scripts').json()])

    def test_date_order_travels_with_the_saved_book(self):
        # #1546: a saved book reopens with its own slash-date order; a book saved
        # without one reopens on auto rather than inheriting the previous book's.
        with self.fixture() as (root,api),contextlib.ExitStack() as stack,TestClient(api) as client:
            for key in ('AUDIOBOOK_PATH','M4B_PATH','CHUNKS_PATH'):
                stack.enter_context(patch.object(routes,key,str(root/os.path.basename(getattr(routes,key)))))
            (root/'state.json').write_text('{"active_book_id":"new-book","speech_date_order":"dmy"}')
            self.assertEqual(200,client.post('/api/scripts/save',json={'name':'book'}).status_code)
            self.assertEqual({'book_id':'new-book','speech_date_order':'dmy'},
                             json.loads((root/'scripts'/'book.meta.json').read_text()))
            (root/'state.json').write_text('{"active_book_id":"other","speech_date_order":"mdy"}')
            loaded=client.post('/api/scripts/load',json={'name':'book'})
            self.assertEqual(200,loaded.status_code,loaded.text)
            self.assertEqual('dmy',json.loads((root/'state.json').read_text())['speech_date_order'])
            (root/'scripts'/'book.meta.json').write_text('{"book_id":"new-book"}')
            self.assertEqual(200,client.post('/api/scripts/load',json={'name':'book'}).status_code)
            self.assertNotIn('speech_date_order',json.loads((root/'state.json').read_text()))

    def test_real_metadata_publication_failure_restores_every_original_saved_artifact(self):
        with self.fixture() as (root,api),TestClient(api,raise_server_exceptions=False) as client:
            before=self.artifacts(root);failed=False
            metadata=root/'scripts'/'book.meta.json'
            def fail_metadata(target):
                nonlocal failed
                if not failed and target==metadata:
                    failed=True;raise OSError('fixture metadata publication disk full')
            with intercept_book_publications(books,before=fail_metadata):
                response=client.post('/api/scripts/save',json={'name':'book'})
            self.assertTrue(failed)
            self.assertEqual(500,response.status_code)
            self.assertEqual(before,self.artifacts(root))
            self.assertFalse((root/'scripts'/books.JOURNAL).exists())

    def test_delete_removes_every_known_companion_and_busy_jobs_refuse_without_changes(self):
        for task in ('batch_review','batch_script',None):
            with self.subTest(task=task),self.fixture() as (root,api),TestClient(api) as client:
                before=self.artifacts(root)
                states={task:{'running':True}} if task else {}
                with patch.object(routes,'process_state',states):
                    response=client.delete('/api/scripts/book')
                self.assertEqual(409 if task else 200,response.status_code,response.text)
                self.assertEqual(before if task else {},self.artifacts(root))

    def test_delete_refuses_the_saved_source_of_the_loaded_book(self):
        with self.fixture() as (root,api),TestClient(api) as client:
            saved = root / 'scripts/book.json'
            state = {'active_book_id':'different-id', 'book_generation':'generation',
                     'input_file_path':str(saved)}
            (root/'state.json').write_text(json.dumps(state))
            before = self.artifacts(root)
            response = client.delete('/api/scripts/book')
            self.assertEqual(409, response.status_code, response.text)
            self.assertIn('currently loaded', response.json()['detail'])
            self.assertEqual(before, self.artifacts(root))

    def test_active_saved_content_repair_requires_switching_books(self):
        with self.fixture() as (root,api):
            saved = root / 'scripts/book.json'
            original = saved.read_bytes()
            (root/'annotated_script.json').write_bytes(original)
            (root/'state.json').write_text(json.dumps({
                'active_book_id':'different-id', 'book_generation':'generation',
                'input_file_path':str(saved)}))
            (root/'chunks.json').write_text('[{"text":"stale"}]')
            (root/'chunks.json.status.jsonl').write_text('{"stale":true}\n')
            before = self.artifacts(root)
            entries = [{'speaker':'Old', 'text':'Repaired book.'}]
            with self.assertRaises(HTTPException) as refused:
                routes._publish_saved_repair(str(saved), entries)
            self.assertEqual(409, refused.exception.status_code)
            self.assertIn('switch books', refused.exception.detail)
            self.assertEqual(before, self.artifacts(root))
            self.assertEqual(original, saved.read_bytes())
            self.assertTrue((root/'chunks.json').exists())
            self.assertTrue((root/'chunks.json.status.jsonl').exists())

    def test_reserved_companion_names_are_rejected_before_writing(self):
        names=('book.voice_config','book.meta','book.review_checkpoint','book.generation_checkpoint',
               'book.generation_quality','book.threepass_checkpoint','book.threepass_manifest',
               'book.json.review_completed')
        with self.fixture() as (root,api),TestClient(api) as client:
            before=self.artifacts(root)
            for name in names:
                with self.subTest(name=name):
                    response=client.post('/api/scripts/save',json={'name':name})
                    self.assertEqual(400,response.status_code,response.text)
                    self.assertEqual(before,self.artifacts(root))

    def test_preflight_and_all_preview_analysis_leave_asgi_event_loop_responsive(self):
        async def run(root,api,path,body,helper):
            started=threading.Event();release=threading.Event();finished=threading.Event()
            original=getattr(routes,helper)
            def held(*args,**kwargs):
                started.set();release.wait(1);finished.set();return original(*args,**kwargs)
            with patch.object(routes,helper,side_effect=held):
                async with httpx.AsyncClient(transport=httpx.ASGITransport(app=api),base_url='http://fixture') as client:
                    task=asyncio.create_task(client.get(path) if body is None else client.post(path,json=body))
                    try:
                        self.assertTrue(await asyncio.to_thread(started.wait,2))
                        self.assertFalse(finished.is_set(),'analysis blocked the event loop')
                        self.assertEqual({'alive':True},(await client.get('/ping')).json())
                    finally:release.set()
                    response=await task;self.assertEqual(200,response.status_code,response.text)
        cases=(('/api/scripts/book/preflight',{},'audit_script'),
               ('/api/scripts/book/repair/deterministic/preview',{'source_filename':'source.txt'},'build_deterministic_repair'),
               ('/api/scripts/book/repair/speakers/preview',None,'build_speaker_review'),
               ('/api/scripts/book/repair/content/preview',None,'build_content_review'))
        for path,body,helper in cases:
            with self.subTest(path=path),self.fixture() as (root,api):
                (root/'scripts/book.json').write_bytes((root/'annotated_script.json').read_bytes())
                asyncio.run(run(root,api,path,body,helper))

    def test_delete_move_failure_rolls_back_complete_family(self):
        with self.fixture() as (root,api),TestClient(api,raise_server_exceptions=False) as client:
            before=self.artifacts(root);injected=[]
            def fail_at(ordinal,name,args):
                # The third post-journal mutation on either protocol: a v3
                # move or a v4 exchange/proven delete (#1660).
                if ordinal==3:
                    injected.append((ordinal,name))
                    raise OSError('fixture removal disk full')
            delete=routes._delete_script_sync;raised=[]
            def record(name):
                try:return delete(name)
                except BaseException as error:raised.append(error);raise
            # The route's own sync function is the boundary: recording there
            # proves the injected OSError escaped, not a signature TypeError.
            with patch.object(routes,'_delete_script_sync',side_effect=record), \
                 book_publication_mutations(books,before=fail_at):
                response=client.delete('/api/scripts/book')
            self.assertEqual(1,len(injected))
            self.assertEqual(3,injected[0][0])
            self.assertIn(injected[0][1],('_move','_exchange'))
            self.assertEqual(1,len(raised))
            self.assertIsInstance(raised[0],OSError)
            self.assertEqual('fixture removal disk full',str(raised[0]))
            self.assertEqual(500,response.status_code)
            self.assertEqual(before,self.artifacts(root))

    def test_process_death_during_save_refuses_read_then_explicitly_recovers_previous_family(self):
        worker='''import os,sys
from pathlib import Path
import core,book_state_transaction as books
from routers import scripts_library as routes
from tests.test_support import book_publication_mutations
root=Path(sys.argv[1])
for module in (routes,core):
 module.DATA_DIR=str(root);module.SCRIPTS_DIR=str(root/'scripts')
 module.SCRIPT_PATH=str(root/'annotated_script.json');module.VOICE_CONFIG_PATH=str(root/'voice_config.json')
def die(ordinal,name,args):
 if ordinal==3:os._exit(77)
with book_publication_mutations(books,after=die):
 routes._save_script_sync(routes.ScriptSaveRequest(name='book'))
'''
        with self.fixture() as (root,api),TestClient(api) as client:
            before=self.artifacts(root)
            result=subprocess.run([sys.executable,'-c',worker,str(root)],capture_output=True,text=True,timeout=HANG_SECONDS)
            self.assertEqual(77,result.returncode,result.stdout+result.stderr)
            self.assertTrue((root/'scripts'/books.JOURNAL).exists())
            interrupted={str(p.relative_to(root)):p.read_bytes() for p in root.rglob('*')
                         if p.is_file() and not p.name.endswith('.lock')}
            refused=client.get('/api/scripts')
            self.assertEqual(409,refused.status_code,refused.text)
            self.assertEqual(interrupted,{str(p.relative_to(root)):p.read_bytes() for p in root.rglob('*')
                                         if p.is_file() and not p.name.endswith('.lock')})
            with books.ensure_book_state(str(root/'scripts')):
                pass
            response=client.get('/api/scripts')
            self.assertEqual(200,response.status_code,response.text)
            self.assertEqual(before,self.artifacts(root))
            self.assertFalse((root/'scripts'/books.JOURNAL).exists())
            self.assertEqual(response.json(),client.get('/api/scripts').json())
