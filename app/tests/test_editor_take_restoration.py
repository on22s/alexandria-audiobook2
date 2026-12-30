"""Restore routes use the actual shared audio lease, cancellation and stores.

Encoded media is real; native serving identity is explicitly a CPU fixture.
"""
import asyncio
from contextlib import contextmanager, ExitStack
import copy
from pathlib import Path
import unittest
from unittest.mock import patch

from fastapi import BackgroundTasks, FastAPI, HTTPException
from fastapi.testclient import TestClient
import core
from routers import editor
import synthesis_recovery_serving as serving
from synthesis_recovery_identity import RecoveryIdentityUnavailable
from synthesis_recovery_serving import NativeRecoveryServingIdentity
from synthesis_workspace import is_synthesis_workspace_supported
from tests.test_support import use_private_cpu_fixture_lock
from tests import test_take_restoration as restore_cases
from tests.refactor_patch_helpers import patch_target


@unittest.skipUnless(is_synthesis_workspace_supported(), 'Registered restore staging requires durable directory storage')
class EditorTakeRestorationTests(unittest.TestCase):
    @contextmanager
    def fixture(self,journal=False,first_take=False):
        with restore_cases.TakeRestorationTests().prepared(journal,first_take=first_take) as args,ExitStack() as stack:
            root,manager,_,request,*_=args
            state=copy.deepcopy(core.process_state)
            for entry in state.values():entry['running']=False
            for module,name,value in (
                (core,'process_state',state),(editor,'process_state',state),
                (core,'_task_claims',{}),(core,'_gpu_leases',{}),(core,'DATA_DIR',str(root)),
                (editor,'DATA_DIR',str(root)),(editor,'SCRIPT_PATH',str(root/'annotated_script.json')),
                (editor,'CONFIG_PATH',manager.config_path),(editor,'project_manager',manager)):
                stack.enter_context(patch_target(module,name,value))
            stack.enter_context(use_private_cpu_fixture_lock())
            api=FastAPI();api.include_router(editor.router)
            client=stack.enter_context(TestClient(api))
            try:yield args,client,state
            finally:
                for name,claim in list(core._task_claims.items()):core.release_gpu_task_claim(name,claim['id'])

    def test_real_route_selects_proven_bytes_and_releases_its_audio_lease(self):
        for journal in (False,True):
            with self.subTest(journal=journal),self.fixture(journal) as (args,client,state):
                root,manager,_,request,origin,original,*_=args
                response=client.post('/api/chunks/0/take_restore',json=vars(request))
                self.assertEqual(response.status_code,200,response.text)
                self.assertEqual(response.json(),{'status':'started'})
                self.assertEqual(state['audio']['status'],'done',state['audio'])
                self.assertFalse(state['audio']['running']);self.assertEqual(core._task_claims,{})
                selected=manager.get_saved_chunks()[0]
                self.assertEqual(selected['audio_revision'],origin['audio_revision'])
                self.assertEqual((root/selected['audio_path']).read_bytes(),original)

    def test_first_take_restores_through_the_editor_again_after_a_new_take(self):
        """#3924: New take, Check & restore, New take, Check & restore, as the Editor sends them."""
        for journal in (False, True):
            with self.subTest(journal=journal), self.fixture(journal, first_take=True) as (args, client, state):
                root, manager, _, request, origin, original, current, displaced, _ = args
                self.assertNotIn('take', origin)
                body = vars(request)
                book = {'expected_book_token': body['expected_book_token'], 'expected_uid': current['uid']}
                for number in range(2):
                    listed = client.get('/api/take_snapshots', params={
                        'expected_book_token': body['expected_book_token'], 'uid': current['uid']}).json()['records']
                    first = [row for row in listed if row['audio_revision'] == origin['audio_revision']]
                    self.assertTrue(first and all(row['has_restore_evidence'] for row in first), listed)
                    response = client.post('/api/chunks/0/take_restore', json={
                        **body, 'version': first[0]['version'], 'expected_audio_path': current['audio_path'],
                        'expected_take': current['take'], 'expected_audio_revision': current['audio_revision']})
                    self.assertEqual(200, response.status_code, response.text)
                    self.assertEqual('done', state['audio']['status'], state['audio'])
                    self.assertEqual({}, core._task_claims)
                    selected = manager.get_saved_chunks()[0]
                    self.assertNotIn('take', selected)
                    self.assertEqual(origin['take_publication'], selected['take_publication'])
                    self.assertEqual(original, (root / selected['audio_path']).read_bytes())
                    if number:
                        break
                    # The Editor's New take button sends the missing counter plus one.
                    edited = client.post('/api/chunks/0', params=book, json={'take': selected.get('take', 0) + 1})
                    self.assertEqual(200, edited.status_code, edited.text)
                    source = root / 'again.wav'
                    source.write_bytes(displaced)
                    manager._publish_generated_chunk_audio(manager.load_chunks()[0], str(source), 'NARRATOR')
                    current = manager.load_chunks()[0]
                    self.assertEqual(1, current['take'])

    def test_a_take_that_is_made_again_and_restored_does_not_revive_an_old_undo(self):
        for journal in (False, True):
            with self.subTest(journal=journal), self.fixture(journal) as (args, client, state):
                root, manager, _, request, _, _, _, displaced, _ = args
                body = vars(request)
                self.assertEqual(200, client.post('/api/chunks/0/take_restore', json=body).status_code)
                self.assertEqual('done', state['audio']['status'], state['audio'])
                before = manager.load_chunks()
                receipt = {'created': editor.time.monotonic(), 'book': editor.get_editor_book_identity(str(root)),
                           'revision': editor.get_snapshot_digest(before), 'chunk': {'uid': 'gone'}, 'index': 1}
                with patch.object(editor, '_deleted_chunk_receipts', {'old': receipt}):
                    manager.update_chunk(0, {'take': 3})
                    source = root / 'again.wav'
                    source.write_bytes(displaced)
                    manager._publish_generated_chunk_audio(manager.load_chunks()[0], str(source), 'NARRATOR')
                    current = manager.load_chunks()[0]
                    self.assertNotEqual(before, [current])
                    again = client.post('/api/chunks/0/take_restore', json={
                        **body, 'expected_audio_path': current['audio_path'], 'expected_take': current['take'],
                        'expected_audio_revision': current['audio_revision']})
                    self.assertEqual(200, again.status_code, again.text)
                    self.assertEqual('done', state['audio']['status'], state['audio'])
                    self.assertEqual(before, manager.load_chunks())
                    self.assertIsNone(receipt['revision'])

    def test_request_refusal_rolls_back_reservation_without_loading_engine_or_repairing_rows(self):
        with self.fixture() as (args,client,state):
            root,manager,_,request,_,_,current,displaced,_=args
            before=(root/'chunks.json').read_bytes()
            with patch.object(manager,'get_engine',side_effect=AssertionError('refused request loaded engine')):
                for change,code in (({'expected_take':True},422),({'expected_uid':'other'},409),
                                    ({'expected_audio_path':'wrong.wav'},409),({'version':'f'*32},409)):
                    response=client.post('/api/chunks/0/take_restore',json={**vars(request),**change})
                    self.assertEqual(response.status_code,code,response.text)
                    self.assertEqual(core._task_claims,{})
            self.assertEqual((root/'chunks.json').read_bytes(),before)
            self.assertEqual((root/current['audio_path']).read_bytes(),displaced)

    def test_queued_restore_excludes_other_audio_then_acknowledged_cancel_avoids_engine(self):
        with self.fixture() as (args,_,state):
            root,manager,_,request,_,_,current,displaced,_=args
            async def exercise():
                tasks=BackgroundTasks();model=editor.TakeRestoreRequest(**vars(request))
                await editor.restore_take_snapshot(0,model,tasks)
                claim=core._task_claims['audio']['id']
                with self.assertRaises(HTTPException):
                    await editor.restore_take_snapshot(0,model,BackgroundTasks())
                self.assertEqual(core._task_claims['audio']['id'],claim)
                self.assertEqual(await editor.cancel_audio(),{'status':'cancelling'})
                self.assertEqual(core._task_claims['audio']['id'],claim)
                await tasks()
            with patch.object(manager,'get_engine',side_effect=AssertionError('queued cancel loaded engine')):
                asyncio.run(exercise())
            self.assertEqual(core._task_claims,{})
            self.assertEqual(state['audio']['status'],'cancelled')
            self.assertEqual((root/current['audio_path']).read_bytes(),displaced)
            self.assertEqual(manager.get_saved_chunks()[0]['audio_revision'],current['audio_revision'])

    def test_cancel_during_final_native_check_retains_lease_until_worker_cleanup(self):
        for journal in (False,True):
            with self.subTest(journal=journal),self.fixture(journal) as (args,client,state):
                root,manager,_,request,_,_,current,displaced,_=args
                calls=[]
                def identity(*args,**kwargs):
                    calls.append(1)
                    if len(calls)==2:
                        claim=core._task_claims['audio']['id']
                        self.assertEqual(editor._apply_audio_cancel(),{'status':'cancelling'})
                        self.assertEqual(core._task_claims['audio']['id'],claim)
                        self.assertTrue(core.is_task_running('audio'))
                    return NativeRecoveryServingIdentity('b'*64,'c'*64,'d'*64)
                with patch('synthesis_recovery_serving.capture_native_custom_serving_identity',side_effect=identity):
                    response=client.post('/api/chunks/0/take_restore',json=vars(request))
                self.assertEqual(response.status_code,200,response.text)
                self.assertEqual(calls,[1,1]);self.assertEqual(state['audio']['status'],'cancelled')
                self.assertEqual(core._task_claims,{})
                row=manager.get_saved_chunks()[0]
                for field in ('audio_path','audio_revision','take'):self.assertEqual(row[field],current[field])
                self.assertEqual((root/row['audio_path']).read_bytes(),displaced)

    def test_worker_dependency_refusal_is_failed_status_with_prior_selection_preserved(self):
        for journal in (False,True):
            with self.subTest(journal=journal),self.fixture(journal) as (args,client,state):
                root,manager,_,request,_,_,current,displaced,_=args
                # Identity change still refuses; a seed-only change is bound
                # by the exact seed proven in the receipt.
                Path(manager.voice_config_path).write_text('{"NARRATOR":{"type":"custom","voice":"Emma","seed":42}}')
                response=client.post('/api/chunks/0/take_restore',json=vars(request))
                self.assertEqual(response.status_code,200,response.text)
                self.assertEqual(state['audio']['status'],'failed')
                self.assertIn('voice or seed',state['audio']['error'])
                self.assertEqual(core._task_claims,{})
                row=manager.get_saved_chunks()[0]
                for field in ('audio_path','audio_revision','take'):self.assertEqual(row[field],current[field])
                self.assertEqual((root/row['audio_path']).read_bytes(),displaced)

    def test_an_unproven_identity_is_explained_without_its_code_word(self):
        """#3771: the Editor showed only a code word, and the log had no reason."""
        files = ('This take cannot be restored, because the app cannot check its own program files. Its audio is still '
                 'saved. Restart the app, then try again. If that does not help, repair the permissions of the program '
                 'files or install the app again.')
        model = ('This take cannot be restored, because the app cannot check the voice model and the libraries that it '
                 'uses now. Its audio is still saved. Restart the app, then try again. If that does not help, generate '
                 'the line again.')
        cases = (('unproven_loaded_app_code', files, 1), ('model_loaded_without_identity', model, 1),
                 ('model_loaded_without_identity', model, 2))   # The second check, before publication.
        for word, sentence, failing_call in cases:
            with self.subTest(word=word, failing_call=failing_call), self.fixture() as (args, client, state):
                root, manager, _, request, _, _, current, displaced, _ = args
                original, calls, refusal = serving.capture_native_serving_identity, [], RecoveryIdentityUnavailable(word)

                def capture(*values, original=original, calls=calls, refusal=refusal, failing_call=failing_call):
                    calls.append(1)
                    if len(calls) == failing_call:
                        raise refusal
                    return original(*values)

                with patch.object(serving, 'capture_native_serving_identity', capture), \
                        patch('take_code_identity.get_take_code_sha256',
                              side_effect=refusal if sentence == files else None), \
                        self.assertLogs('AlexandriaUI', 'WARNING') as logs:
                    response = client.post('/api/chunks/0/take_restore', json=vars(request))
                self.assertEqual(200, response.status_code, response.text)
                self.assertEqual(failing_call, len(calls))
                self.assertEqual('failed', state['audio']['status'])
                self.assertEqual(sentence, state['audio']['error'])
                self.assertNotIn(word, str(state['audio']))
                self.assertIn(word, '\n'.join(logs.output))
                self.assertEqual({}, core._task_claims)
                row = manager.get_saved_chunks()[0]
                for field in ('audio_path', 'audio_revision', 'take'):
                    self.assertEqual(current[field], row[field])
                self.assertEqual(displaced, (root / row['audio_path']).read_bytes())


if __name__=='__main__':unittest.main()
