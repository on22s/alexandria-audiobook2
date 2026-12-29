"""Actual encoded-byte/store restore boundaries with declared serving identity.

No native model, GPU, ASR or listening claim follows from these CPU fixtures.
"""
from contextlib import contextmanager, ExitStack
import copy
from functools import partial
import hashlib
import json
import os
from pathlib import Path
import subprocess
import signal
import threading
import time
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from audio_take_history import AudioTakeHistory
from book_state_transaction import get_book_operation_token
from synthesis_recovery_serving import NativeRecoveryServingIdentity
from synthesis_workspace import is_synthesis_workspace_supported
from take_publication import KEY
from take_restoration import capture_restore_target, restore_editor_take
from tests import test_take_publication as publication_cases
from tests.test_support import HANG_SECONDS


class TakeRestorationTests(unittest.TestCase):
    @staticmethod
    def legacy_receipt(manager, receipt, version):
        from take_publication import get_receipt_voice_digest
        legacy = copy.deepcopy(receipt)
        if version == 1:
            legacy.pop('seed')
        legacy['version'] = version
        selected = manager.get_voice_config_for_update().get('NARRATOR') or {}
        legacy['dependencies']['voice_sha256'] = get_receipt_voice_digest(
            version, selected, legacy.get('seed'))
        return legacy

    fixture=publication_cases.TakePublicationTests.fixture
    owner=publication_cases.TakePublicationTests.owner
    engine=publication_cases.TakePublicationTests.engine
    admission=publication_cases.TakePublicationTests.admission
    render=publication_cases.TakePublicationTests.render

    @contextmanager
    def prepared(self,journal=False,encoded_suffix=None,before_retake=None,category='custom',chunk_changes=None,batch_seed=None,reproducible_take=None,first_take=False):
        with self.fixture(journal,prior=not first_take) as (root,manager,_,fresh),self.owner():
            if first_take:
                # A new book's line has no audio and no counter until a second take is asked for.
                rows=manager.load_chunks();del rows[0]['take'];manager.save_chunks(rows)
            if chunk_changes:
                rows=manager.load_chunks()
                rows[0].update(copy.deepcopy(chunk_changes))
                manager.save_chunks(rows)
            engine=self.engine(category)
            Path(manager.config_path).write_text(json.dumps({'tts':{
                **engine.get_model_settings(),'synthesis_recovery':engine._synthesis_recovery}}))
            manager.invalidate_config_cache()
            voice={'type':'custom','voice':'Ryan','seed':42}
            if category=='clone':
                voice={'type':'clone','ref_audio':str(fresh),'ref_text':'Synthetic reference.', 'seed':42}
            elif category=='lora':
                adapter=root/'fixture-adapter';adapter.mkdir()
                voice={'type':'lora','adapter_path':str(adapter), 'adapter_generation_sha256':'a'*64,
                       'character_style':'quietly', 'seed':42}
            voices={'NARRATOR':voice}
            Path(manager.voice_config_path).write_text(json.dumps(voices))
            published=voices if batch_seed is None else {'NARRATOR':{**voice,'seed':batch_seed}}
            chunk=manager.load_chunks()[0]
            if reproducible_take is not None:
                from tts import get_chunk_seed, get_reproducible_voice_config
                config=json.loads(Path(manager.config_path).read_text())
                config['tts']['reproducible_takes']=True
                Path(manager.config_path).write_text(json.dumps(config))
                manager.invalidate_config_cache()
                seed=get_chunk_seed(chunk['text'],reproducible_take)
                published={'NARRATOR':get_reproducible_voice_config(voices,seed,
                    take=reproducible_take)['NARRATOR']}
            from pronunciation import ensure_occurrence_pronunciation_context
            from project import get_pronunciation_render_context
            if chunk.get('pronunciation_rules'):
                chunk={**chunk,'_pronunciation_context':get_pronunciation_render_context(
                    voices,chunk,0,engine.get_model_settings())}
            parent,admitted=self.admission(manager,engine,chunk,published)
            with ensure_occurrence_pronunciation_context(chunk,chunk.get('_pronunciation_context')):
                pcm,_,synthesis,observed=self.render(root,engine,parent,chunk,category=category)
            def encode(source,name):
                import soundfile as sf
                destination=root/'voicelines'/(name+encoded_suffix)
                if encoded_suffix=='.mp3':
                    subprocess.run(['ffmpeg','-nostdin','-v','error','-y','-i',str(source),str(destination)],
                        check=True,capture_output=True,timeout=15)
                else:
                    samples,rate=sf.read(source)
                    sf.write(destination,samples,rate)
                return destination.relative_to(root).as_posix()
            with ExitStack() as stack:
                if encoded_suffix:stack.enter_context(patch.object(manager,'_export_chunk_audio',side_effect=encode))
                manager._publish_generated_chunk_audio({**chunk,'_synthesis_receipt':synthesis,'_speech_input':observed},
                    str(pcm),'NARRATOR',recovery_parent=parent,publication_admission=admitted)
            origin=copy.deepcopy(manager.load_chunks()[0]);original=(root/origin['audio_path']).read_bytes()
            if before_retake:before_retake(root,manager,origin)
            manager.update_chunk(0,{'take':1 if first_take else 3})
            manager._publish_generated_chunk_audio(manager.load_chunks()[0],str(fresh),'NARRATOR')
            current=copy.deepcopy(manager.load_chunks()[0]);displaced=(root/current['audio_path']).read_bytes()
            self.assertNotEqual(original,displaced)
            with AudioTakeHistory(root)._locked() as document:
                saved=copy.deepcopy(next(row for row in document['records']
                    if row['audio_revision']==origin['audio_revision']))
            request=SimpleNamespace(expected_book_token=get_book_operation_token(root),
                source_book_token=get_book_operation_token(root),expected_uid=current['uid'],
                expected_audio_revision=current['audio_revision'],expected_audio_path=current['audio_path'],
                expected_take=current['take'],version=saved['version'],sha256=saved['sha256'])
            identity=NativeRecoveryServingIdentity('b'*64,'c'*64,'d'*64)
            with patch.object(manager,'get_engine',return_value=engine), \
                    patch('synthesis_recovery_serving.capture_native_'+category+'_serving_identity',return_value=identity):
                yield root,manager,engine,request,origin,original,current,displaced,saved

    @unittest.skipUnless(is_synthesis_workspace_supported(), 'Registered restore staging requires durable directory storage')
    def test_restore_selects_original_bytes_counter_and_complete_proof_in_both_stores(self):
        for journal in (False,True):
            with self.subTest(journal=journal),self.prepared(journal) as args:
                root,manager,_,request,origin,original,current,displaced,saved=args
                expected=capture_restore_target(manager,0,request)
                row=restore_editor_take(manager,0,request,expected)
                self.assertEqual(row['take'],origin['take'])
                self.assertEqual(row['audio_revision'],origin['audio_revision'])
                self.assertEqual(row[KEY],origin[KEY])
                self.assertEqual(row['synthesis_receipt'],origin['synthesis_receipt'])
                self.assertEqual((root/row['audio_path']).read_bytes(),original)
                self.assertEqual(hashlib.sha256(original).hexdigest(),row[KEY]['audio']['sha256'])
                self.assertEqual(row['text'],current['text'])
                self.assertEqual(row['speaker'],current['speaker'])
                with AudioTakeHistory(root)._locked() as document:
                    held=next(record for record in document['records']
                        if record['audio_revision']==current['audio_revision'])
                    self.assertEqual((root/'take_history'/f"{held['version']}{held['suffix']}").read_bytes(),displaced)
                    self.assertEqual(next(record for record in document['records']
                        if record['version']==saved['version']),saved)
                from synthesis_workspace import SynthesisWorkspaceRegistry
                with SynthesisWorkspaceRegistry(root) as registry:self.assertEqual(registry.body['rows'],{})

    def edit_saved_take(self,root,saved,edit):
        history=AudioTakeHistory(root)
        with history._locked() as document:
            record=next(row for row in document['records'] if row['version']==saved['version'])
            edit(record['captured'])
            history._save(document)

    @unittest.skipUnless(is_synthesis_workspace_supported(), 'Registered restore staging requires durable directory storage')
    def test_first_take_without_a_counter_restores_and_keeps_matching_its_receipt(self):
        """#3924: the counter appears with the second take, so the first receipt hashed a line without one."""
        from project import ProjectManager, get_chunk_generation_inputs
        from publication_chunks import _matches_publication
        for journal in (False,True):
            with self.subTest(journal=journal),self.prepared(journal,first_take=True) as args:
                root,manager,_,request,origin,original,current,displaced,saved=args
                self.assertNotIn('take',origin)
                self.assertNotIn('take',saved['captured']['generation_inputs'])
                self.assertEqual(current['take'],1)
                returned=restore_editor_take(manager,0,request,capture_restore_target(manager,0,request))
                # A manager that did not write the restore reads the same row from disk.
                for row in (returned,manager.load_chunks()[0],ProjectManager(str(root)).load_chunks()[0]):
                    self.assertNotIn('take',row)
                    self.assertEqual(get_chunk_generation_inputs(row),get_chunk_generation_inputs(origin))
                    for field in ('audio_revision','synthesis_receipt','status',KEY):
                        self.assertEqual(row[field],origin[field])
                    self.assertEqual((root/row['audio_path']).read_bytes(),original)
                    self.assertTrue(_matches_publication(
                        manager,row,0,manager.get_voice_config_for_update(),row[KEY]))
                with AudioTakeHistory(root)._locked() as document:
                    held=next(row for row in document['records'] if row['audio_revision']==current['audio_revision'])
                    self.assertEqual(held['captured']['take'],1)
                    self.assertEqual((root/'take_history'/f"{held['version']}{held['suffix']}").read_bytes(),displaced)
                    self.assertIn(saved,document['records'])

    @unittest.skipUnless(is_synthesis_workspace_supported(), 'Registered restore staging requires durable directory storage')
    def test_restored_first_take_is_archived_and_restored_again(self):
        """The counter may or may not return before the next render; every saved copy stays usable."""
        for journal in (False,True):
            for counter in (1,None):
                with self.subTest(journal=journal,counter=counter),self.prepared(journal,first_take=True) as args:
                    root,manager,_,request,origin,original,_,displaced,_=args
                    restore_editor_take(manager,0,request,capture_restore_target(manager,0,request))
                    again=root/'again.wav'
                    for _ in range(2):
                        if counter is not None:manager.update_chunk(0,{'take':counter})
                        again.write_bytes(displaced)
                        manager._publish_generated_chunk_audio(manager.load_chunks()[0],str(again),'NARRATOR')
                        current=manager.load_chunks()[0]
                        self.assertEqual(current.get('take'),counter)
                        self.assertEqual((root/current['audio_path']).read_bytes(),displaced)
                        with AudioTakeHistory(root)._locked() as document:
                            records=[row for row in document['records'] if row['audio_revision']==origin['audio_revision']]
                        retry=SimpleNamespace(**{**vars(request),'version':records[-1]['version'],
                            'expected_audio_path':current['audio_path'],'expected_take':counter,
                            'expected_audio_revision':current['audio_revision']})
                        for record in records:
                            capture_restore_target(manager,0,SimpleNamespace(**{**vars(retry),'version':record['version']}))
                        row=restore_editor_take(manager,0,retry,capture_restore_target(manager,0,retry))
                        self.assertNotIn('take',row)
                        self.assertEqual(row[KEY],origin[KEY])
                        self.assertEqual((root/row['audio_path']).read_bytes(),original)

    @unittest.skipUnless(is_synthesis_workspace_supported(), 'Registered restore staging requires durable directory storage')
    def test_first_and_numbered_takes_replace_each_other(self):
        """Both takes come from the generate loop, and each brings back its own counter or lack of one."""
        class Model:
            renders=0
            def generate_custom_voice(self,**_):
                self.renders+=1
                return [np.sin(np.arange(2400)*.1*self.renders)*.2],24000
        identity=NativeRecoveryServingIdentity('b'*64,'c'*64,'d'*64)
        for journal in (False,True):
            with self.subTest(journal=journal),self.fixture(journal,prior=False) as (root,manager,_,_),self.owner():
                rows=manager.load_chunks();del rows[0]['take'];manager.save_chunks(rows)
                engine=self.engine();engine._local_custom_model=Model()
                Path(manager.config_path).write_text(json.dumps({'tts':{
                    **engine.get_model_settings(),'synthesis_recovery':engine._synthesis_recovery}}))
                manager.invalidate_config_cache()
                Path(manager.voice_config_path).write_text(json.dumps(
                    {'NARRATOR':{'type':'custom','voice':'Ryan','seed':42}}))
                with patch.object(manager,'get_engine',return_value=engine), \
                        patch('synthesis_recovery.capture_native_serving_identity',return_value=identity), \
                        patch('synthesis_recovery_serving.capture_native_custom_serving_identity',return_value=identity):
                    def render():
                        success,detail=manager.generate_chunk_audio(0)
                        self.assertTrue(success,detail)
                        row=copy.deepcopy(manager.load_chunks()[0])
                        return row,(root/row['audio_path']).read_bytes()
                    first=render()
                    manager.update_chunk(0,{'take':1})
                    numbered=render()
                    self.assertNotEqual(first[1],numbered[1])
                    for wanted,audio in (first,numbered,first):
                        current=manager.load_chunks()[0]
                        with AudioTakeHistory(root)._locked() as document:
                            saved=next(row for row in document['records'] if row['audio_revision']==wanted['audio_revision'])
                        token=get_book_operation_token(root)
                        request=SimpleNamespace(expected_book_token=token,source_book_token=token,
                            expected_uid=current['uid'],expected_audio_revision=current['audio_revision'],
                            expected_audio_path=current['audio_path'],expected_take=current.get('take'),
                            version=saved['version'],sha256=saved['sha256'])
                        restore_editor_take(manager,0,request,capture_restore_target(manager,0,request))
                        row=manager.load_chunks()[0]
                        self.assertEqual({key:row[key] for key in ('take',KEY) if key in row},
                            {key:wanted[key] for key in ('take',KEY) if key in wanted})
                        self.assertEqual((root/row['audio_path']).read_bytes(),audio)

    @unittest.skipUnless(is_synthesis_workspace_supported() and hasattr(os, 'fork'),
                         'Registered restore staging requires durable directory storage')
    def test_process_death_leaves_a_first_take_selected_completely_or_not_at_all(self):
        """The audio choice and the removed counter are one write, so a new reader sees both or neither."""
        import project
        def stop_after(call,code,reached):
            def run(*positional,**named):
                result=call(*positional,**named)
                if reached(positional,named):os._exit(code)
                return result
            return run
        for journal in (False,True):
            for boundary,code in (('slot-install',82),('selected-metadata',83)):
                with self.subTest(journal=journal,boundary=boundary),self.prepared(journal,first_take=True) as args:
                    root,manager,engine,request,origin,original,current,displaced,_=args
                    expected=capture_restore_target(manager,0,request)
                    pid=os.fork()
                    if pid==0:
                        try:
                            with ExitStack() as stack:
                                if boundary=='slot-install':
                                    stack.enter_context(patch('project.publish_audio_output',side_effect=stop_after(
                                        project.publish_audio_output,code,lambda args,_:'.slot-' in str(args[1]))))
                                else:
                                    stack.enter_context(patch.object(manager,'_update_chunk_fields_by_uid',side_effect=stop_after(
                                        manager._update_chunk_fields_by_uid,code,lambda _,named:named.get(KEY) is not None)))
                                restore_editor_take(manager,0,request,expected)
                            os._exit(97)  # completed without reaching the boundary
                        finally:
                            os._exit(98)
                    end=time.monotonic()+HANG_SECONDS
                    done,status=os.waitpid(pid,os.WNOHANG)
                    while not done:
                        if time.monotonic()>end:
                            os.kill(pid,signal.SIGKILL);os.waitpid(pid,0)
                            self.fail(f'restore child hung before {boundary}')
                        time.sleep(.05)
                        done,status=os.waitpid(pid,os.WNOHANG)
                    self.assertEqual(os.waitstatus_to_exitcode(status),code)
                    recovered=project.ProjectManager(str(root))
                    row=recovered.load_chunks()[0]
                    if boundary=='slot-install':
                        self.assertEqual((row['audio_revision'],row['take']),(current['audio_revision'],1))
                        self.assertEqual((root/row['audio_path']).read_bytes(),displaced)
                        with patch.object(recovered,'get_engine',return_value=engine):
                            restore_editor_take(recovered,0,request,capture_restore_target(recovered,0,request))
                        row=recovered.load_chunks()[0]
                    self.assertNotIn('take',row)
                    self.assertEqual(row[KEY],origin[KEY])
                    self.assertEqual((root/row['audio_path']).read_bytes(),original)

    @unittest.skipUnless(is_synthesis_workspace_supported(), 'Registered restore staging requires durable directory storage')
    def test_first_take_keeps_its_speech_check_and_seed(self):
        """The speech receipt hashes the same inputs; numbered seeds count a missing counter as take 0."""
        from speech_verification_receipt import get_speech_verification_chunk_digest
        from take_publication import validate_take_publication
        from tts import get_chunk_seed
        with self.prepared(first_take=True,reproducible_take=0) as args:
            root,manager,_,request,origin,original,_,_,_=args
            self.assertTrue(manager._load_tts_config()['reproducible_takes'])
            self.assertEqual(origin[KEY]['seed'],42)
            row=restore_editor_take(manager,0,request,capture_restore_target(manager,0,request))
            self.assertEqual(validate_take_publication(row),origin[KEY])
            self.assertEqual(get_speech_verification_chunk_digest(row),get_speech_verification_chunk_digest(origin))
            self.assertEqual(get_chunk_seed(row['text'],row.get('take',0)),get_chunk_seed(origin['text']))
            self.assertEqual((root/row['audio_path']).read_bytes(),original)

    @unittest.skipUnless(is_synthesis_workspace_supported(), 'Registered restore staging requires durable directory storage')
    def test_damaged_counters_are_refused_and_never_read_as_a_first_take(self):
        unknown='saved take counter is unknown'
        differs='Saved inputs or audio evidence differ'
        absent=object()
        damaged=(True,False,-1,'0','',0.0,1.0,[],[0],{},{'take':0})
        cases=[(value,value,unknown) for value in (*damaged,None)]
        # The two saved copies of the counter disagree, or only the hash still knows it.
        cases+=[(value,absent,unknown) for value in damaged]
        cases+=[(None,0,unknown),(0,absent,differs),(0,None,differs)]
        with self.prepared(first_take=True) as args:
            root,manager,_,request,_,_,current,displaced,saved=args
            before=(root/'chunks.json').read_bytes()
            def refuse(counter,recorded,message):
                def edit(captured):
                    captured['take']=counter
                    captured['generation_inputs'].pop('take',None)
                    if recorded is not absent:captured['generation_inputs']['take']=recorded
                self.edit_saved_take(root,saved,edit)
                with self.subTest(counter=counter,recorded=recorded), \
                        self.assertRaisesRegex(ValueError,message):
                    capture_restore_target(manager,0,request)
            with patch.object(manager,'get_engine',side_effect=AssertionError('damaged counter loaded engine')):
                for case in cases:refuse(*case)
                for inputs in (None,[],'take'):
                    self.edit_saved_take(root,saved,partial(dict.update,take=None,generation_inputs=inputs))
                    with self.subTest(inputs=inputs),self.assertRaisesRegex(ValueError,unknown):
                        capture_restore_target(manager,0,request)
            self.assertEqual((root/'chunks.json').read_bytes(),before)
            self.assertEqual((root/current['audio_path']).read_bytes(),displaced)
        with self.prepared() as args:
            # A numbered take whose counter was erased still fails its receipt hash.
            root,manager,_,request,origin,_,_,_,saved=args
            self.assertEqual(origin['take'],2)
            def erase(captured):
                captured['take']=None;del captured['generation_inputs']['take']
            self.edit_saved_take(root,saved,erase)
            with self.assertRaisesRegex(ValueError,differs):capture_restore_target(manager,0,request)

    @unittest.skipUnless(is_synthesis_workspace_supported(), 'Registered restore staging requires durable directory storage')
    def test_a_restorable_counter_is_absent_or_a_whole_number_and_returns_as_recorded(self):
        from hypothesis import example, given, strategies as st
        from chunk_status_journal import ChunkStatusJournal
        from project import get_chunk_generation_inputs
        from synthesis_recovery_identity import get_recovery_digest
        from take_restoration import _get_candidate
        from tests import hypothesis_profile
        absent=object()
        counters=st.one_of(st.just(absent),st.none(),st.booleans(),st.integers(),st.text(max_size=4),
            st.floats(allow_nan=False,allow_infinity=False),st.lists(st.integers(),max_size=2),
            st.dictionaries(st.text(max_size=4),st.integers(),max_size=2))
        with self.prepared(first_take=True) as args:
            _,_,_,_,_,_,current,_,saved=args

            @hypothesis_profile.ACTIVE_SETTINGS
            @given(counters,st.one_of(st.just(absent),st.none(),st.integers(min_value=0)))
            @example(absent,1)
            @example(None,1)
            @example(False,absent)
            @example(0,1)
            def check(counter,selected):
                # The take was rendered, hashed and archived with this counter.
                record=copy.deepcopy(saved)
                captured=record['captured'];inputs=captured['generation_inputs']
                captured['take']=None if counter is absent else counter
                if counter is not absent:inputs['take']=counter
                captured[KEY]['dependencies']['inputs_sha256']=get_recovery_digest(inputs)
                row={**current,'take':selected}
                if selected is absent:del row['take']
                if not (counter is absent or type(counter) is int and counter>=0):
                    with self.assertRaisesRegex(ValueError,'counter is unknown'):_get_candidate(row,record)
                    return
                candidate,proof=_get_candidate(row,record)
                restored=ChunkStatusJournal.get_row_for_save({**row,'take':candidate.get('take'),KEY:proof})
                self.assertEqual(get_chunk_generation_inputs(restored),inputs)
                self.assertEqual(get_recovery_digest(get_chunk_generation_inputs(restored)),
                    proof['dependencies']['inputs_sha256'])
            check()

    @unittest.skipUnless(is_synthesis_workspace_supported(), 'Registered restore staging requires durable directory storage')
    def test_restore_refuses_stop_before_final_journal_append(self):
        # F02: the slot copy and the row selection are separate durable
        # writes. A stop acknowledged during the final journal serialization
        # must refuse the selection; validating only while reading the target
        # leaves the historical take selected after an acknowledged cancel.
        import core
        import chunk_status_journal as journal_module
        from audio_generation_owner import AudioGenerationCancelled
        for stop in ('cancel', 'replace'):
            with self.subTest(stop=stop), self.prepared(journal=True) as args:
                root, manager, _, request, origin, original, current, displaced, saved = args
                states = {'audio': dict(running=True, status='running',
                                        cancel=False, logs=[])}
                claim = 'a' * 32
                seen = {}
                real_bytes = journal_module._get_json_bytes

                def change():
                    if seen.get('acknowledged'):
                        return
                    with core._gpu_lock:
                        if stop == 'cancel':
                            states['audio']['cancel'] = True
                        else:
                            core._task_claims['audio'] = {
                                'id': 'd' * 32, 'phase': 'started'}
                    seen['acknowledged'] = True

                def serialized(data):
                    if (data.get('type') == 'update'
                            and data['changes'].get('audio_revision')
                            == origin['audio_revision']):
                        change()
                    return real_bytes(data)

                def work():
                    try:
                        restore_editor_take(manager, 0, request, current)
                    except BaseException as error:  # noqa: BLE001 - classified below
                        seen['error'] = error

                with patch.object(core, '_task_claims',
                                  {'audio': {'id': claim, 'phase': 'started'}}), \
                     patch.object(core, '_gpu_leases', {}), \
                     patch.object(core, 'process_state', states), \
                     patch.object(journal_module, '_get_json_bytes', serialized):
                    core._run_owned_background_task(
                        'audio', claim, work, already_started=True)
                self.assertTrue(seen.get('acknowledged'))
                self.assertIsInstance(seen.get('error'), AudioGenerationCancelled)
                row = manager.load_chunks()[0]
                self.assertEqual(current['audio_revision'], row['audio_revision'])
                self.assertEqual(displaced, (root / row['audio_path']).read_bytes())

    @unittest.skipUnless(is_synthesis_workspace_supported(), 'Registered restore staging requires durable directory storage')
    def test_changed_batch_seed_cannot_erase_proven_take(self):
        for changed in (999, -1):
            with self.subTest(changed=changed), self.prepared(batch_seed=123) as args:
                root,manager,_,request,origin,original,_,_,_=args
                self.assertEqual(origin[KEY]['version'],3)
                self.assertEqual(origin[KEY]['seed'],123)
                config=json.loads(Path(manager.config_path).read_text())
                config['tts']['batch_seed']=changed
                Path(manager.config_path).write_text(json.dumps(config))
                manager.invalidate_config_cache()
                self.assertEqual(manager._load_tts_config().get('batch_seed'),changed)
                restored=restore_editor_take(manager,0,request,capture_restore_target(manager,0,request))
                self.assertEqual((root/restored['audio_path']).read_bytes(),original)
                self.assertEqual(restored['audio_revision'],origin['audio_revision'])

    @unittest.skipUnless(is_synthesis_workspace_supported(), 'Registered restore staging requires durable directory storage')
    def test_real_generate_loop_editor_string_seed_and_later_changes(self):
        class Model:
            def generate_custom_voice(self, **kwargs):
                return [np.sin(np.arange(2400) * .1) * .2], 24000
        identity=NativeRecoveryServingIdentity('b'*64,'c'*64,'d'*64)
        for case in ('string_seed','seed_only_change','tampered_seed','voice_mismatch'):
            with self.subTest(case=case), self.fixture() as (root,manager,_,fresh), self.owner():
                engine=self.engine();engine._local_custom_model=Model()
                Path(manager.config_path).write_text(json.dumps({'tts':{
                    **engine.get_model_settings(),'synthesis_recovery':engine._synthesis_recovery}}))
                manager.invalidate_config_cache()
                saved={'type':'custom','voice':'Ryan','seed':'42' if case=='string_seed' else 42}
                Path(manager.voice_config_path).write_text(json.dumps({'NARRATOR':saved}))
                with patch.object(manager,'get_engine',return_value=engine), \
                        patch('synthesis_recovery.capture_native_serving_identity',return_value=identity), \
                        patch('synthesis_recovery_serving.capture_native_custom_serving_identity',return_value=identity), \
                        patch('speech_verification.verify_finished_speech',side_effect=AssertionError('ASR must stay off')):
                    success,payload=manager.generate_chunk_audio(0)
                    self.assertTrue(success,payload)
                    origin=copy.deepcopy(manager.load_chunks()[0])
                    original=(root/origin['audio_path']).read_bytes()
                    self.assertEqual(origin[KEY]['seed'],42)
                    self.assertEqual(origin[KEY]['version'],3)
                    manager.update_chunk(0,{'take':3})
                    manager._publish_generated_chunk_audio(manager.load_chunks()[0],str(fresh),'NARRATOR')
                current=copy.deepcopy(manager.load_chunks()[0]);displaced=(root/current['audio_path']).read_bytes()
                self.assertNotEqual(original,displaced)
                with AudioTakeHistory(root)._locked() as document:
                    saved_row=copy.deepcopy(next(row for row in document['records']
                        if row['audio_revision']==origin['audio_revision']))
                request=SimpleNamespace(expected_book_token=get_book_operation_token(root),
                    source_book_token=get_book_operation_token(root),expected_uid=current['uid'],
                    expected_audio_revision=current['audio_revision'],expected_audio_path=current['audio_path'],
                    expected_take=current['take'],version=saved_row['version'],sha256=saved_row['sha256'])
                with patch.object(manager,'get_engine',return_value=engine), \
                        patch('synthesis_recovery_serving.capture_native_custom_serving_identity',return_value=identity):
                    if case=='seed_only_change':
                        voices=manager.get_voice_config_for_update()
                        voices['NARRATOR']={**voices['NARRATOR'],'seed':43}
                        Path(manager.voice_config_path).write_text(json.dumps(voices))
                    elif case=='voice_mismatch':
                        Path(manager.voice_config_path).write_text(json.dumps(
                            {'NARRATOR':{'type':'custom','voice':'Emma','seed':42}}))
                    elif case=='tampered_seed':
                        history=AudioTakeHistory(root)
                        with history._locked() as document:
                            record=next(row for row in document['records'] if row['version']==saved_row['version'])
                            record['captured'][KEY]['seed']=44;history._save(document)
                    if case in ('tampered_seed','voice_mismatch'):
                        with self.assertRaises(ValueError):
                            restore_editor_take(manager,0,request,capture_restore_target(manager,0,request))
                        self.assertEqual((root/current['audio_path']).read_bytes(),displaced)
                    else:
                        restored=restore_editor_take(manager,0,request,capture_restore_target(manager,0,request))
                        self.assertEqual((root/restored['audio_path']).read_bytes(),original)
                        self.assertEqual(restored[KEY],origin[KEY])

    @unittest.skipUnless(is_synthesis_workspace_supported(), 'Registered restore staging requires durable directory storage')
    def test_stored_seed_only_change_is_bound_by_proven_seed(self):
        with self.prepared() as args:
            root,manager,_,request,_,original,_,_,_=args
            voices=manager.get_voice_config_for_update()
            voices['NARRATOR']={**voices['NARRATOR'],'seed':43}
            Path(manager.voice_config_path).write_text(json.dumps(voices))
            restored=restore_editor_take(manager,0,request,capture_restore_target(manager,0,request))
            self.assertEqual((root/restored['audio_path']).read_bytes(),original)
            self.assertEqual(restored[KEY]['seed'],42)

    @unittest.skipUnless(is_synthesis_workspace_supported(), 'Registered restore staging requires durable directory storage')
    def test_reproducible_take_binds_effective_seed_and_restores(self):
        from tts import CHUNK_SEED_PRIME
        with self.prepared(reproducible_take=2,chunk_changes={'take':2}) as args:
            root,manager,_,request,origin,original,_,_,_=args
            self.assertEqual(origin[KEY]['seed'],(42+2*CHUNK_SEED_PRIME)%(2**31))
            self.assertEqual(manager._load_tts_config().get('reproducible_takes'),True)
            restored=restore_editor_take(manager,0,request,capture_restore_target(manager,0,request))
            self.assertEqual((root/restored['audio_path']).read_bytes(),original)
            self.assertEqual(restored[KEY],origin[KEY])

    @unittest.skipUnless(is_synthesis_workspace_supported(), 'Registered restore staging requires durable directory storage')
    def test_a_line_of_a_third_spelling_restores_when_its_shared_voice_changes_later(self):
        """#3698: two cards with one voice speak for `narrator`, and the book changes that voice on line 1."""
        from publication_chunks import _matches_publication
        card={'type':'custom','voice':'Eric','seed':42,'versions':{'older':{'type':'custom','voice':'Ryan'}},
              'version_timeline':[{'from_index':0,'version_id':'older'},{'from_index':1,'version_id':None}]}
        with self.prepared(chunk_changes={'speaker':'narrator'}) as args:
            root,manager,_,request,origin,original,_,_,_=args
            for spelling,same in (('Eric',True),('Dylan',False)):
                voices={'NARRATOR':card,'Narrator':{**card,'voice':spelling}}
                Path(manager.voice_config_path).write_text(json.dumps(voices))
                with self.subTest(same=same):
                    self.assertIs(same,_matches_publication(manager,origin,0,voices,origin[KEY]))
                    if same:
                        target=capture_restore_target(manager,0,request)
                        try:
                            restored=restore_editor_take(manager,0,request,target)
                        except ValueError as refusal:
                            self.fail(f'The restore was refused: {refusal}')
                        self.assertEqual((root/restored['audio_path']).read_bytes(),original)

    @unittest.skipUnless(is_synthesis_workspace_supported(), 'Registered restore staging requires durable directory storage')
    def test_legacy_v1_take_restores_when_current_evidence_matches(self):
        with self.prepared() as args:
            root,manager,_,request,_,original,_,_,saved=args
            history=AudioTakeHistory(root)
            with history._locked() as document:
                record=next(row for row in document['records'] if row['version']==saved['version'])
                legacy=self.legacy_receipt(manager,record['captured'][KEY],1)
                record['captured'][KEY]=legacy
                history._save(document)
            restored=restore_editor_take(manager,0,request,capture_restore_target(manager,0,request))
            self.assertEqual((root/restored['audio_path']).read_bytes(),original)
            self.assertEqual(restored[KEY]['version'],1)

    @unittest.skipUnless(is_synthesis_workspace_supported(), 'Registered restore staging requires durable directory storage')
    def test_a_release_stops_a_restore_only_when_it_changes_audio_code(self):
        import take_code_identity
        get_source=take_code_identity._get_loaded_app_source
        get_cached=take_code_identity._get_loaded_take_code
        self.addCleanup(get_cached.cache_clear)

        def get_release(*edits):
            """The serving identity of an app whose source has these (module, old, new) edits."""
            def read(name):
                source=get_source(name)
                for module,old,new in edits:
                    if module==name:
                        self.assertIn(old.encode(),source)
                        source=source.replace(old.encode(),new.encode(),1)
                return source
            get_cached.cache_clear()
            with patch.object(take_code_identity,'_get_loaded_app_source',read):
                return NativeRecoveryServingIdentity(take_code_identity.get_take_code_sha256(),'c'*64,'d'*64)

        saving=get_release()
        ends="has_trailing_punctuation(text, '.!?。！？', also_closing)"
        audio_edit=get_release(('speech_policy',ends,ends.replace('？','？…')))
        other_edits=get_release(
            ('speech_policy','def is_sentence_terminated','# A new comment.\ndef get_new_value():\n    return 1\n\n\n'
             'def is_sentence_terminated'),
            ('project','failed: {get_render_failure_reason(msg)}")',
             'did not render: {get_render_failure_reason(msg)}")'))
        with self.prepared() as (root,manager,_,request,_,original,current,displaced,saved):
            history=AudioTakeHistory(root)
            with history._locked() as document:
                record=next(row for row in document['records'] if row['version']==saved['version'])
                record['captured'][KEY]['dependencies']['serving_sha256']=saving.sha256
                history._save(document)
            capture='synthesis_recovery_serving.capture_native_custom_serving_identity'
            with patch(capture,return_value=audio_edit):
                with self.assertRaisesRegex(ValueError,'native execution dependencies differ'):
                    restore_editor_take(manager,0,request,capture_restore_target(manager,0,request))
            self.assertEqual((root/current['audio_path']).read_bytes(),displaced)
            with patch(capture,return_value=other_edits):
                restored=restore_editor_take(manager,0,request,capture_restore_target(manager,0,request))
            self.assertEqual((root/restored['audio_path']).read_bytes(),original)

    @unittest.skipUnless(is_synthesis_workspace_supported(), 'Registered restore staging requires durable directory storage')
    def test_loaded_code_release_change_makes_old_receipts_audition_only(self):
        from synthesis_recovery_code import get_live_callable_sha256
        from take_code_identity import get_take_code_sha256
        from take_publication import validate_take_publication

        def fixture_inference():
            return None

        def fingerprint(take_code):
            return get_live_callable_sha256({'inference':fixture_inference},
                code_files=[__file__],state={'serving':{'take_code_sha256':take_code}})

        changed=NativeRecoveryServingIdentity(fingerprint('f'*64),'c'*64,'d'*64)
        self.assertNotEqual(changed.sha256,fingerprint(get_take_code_sha256()))
        for version in (2,1):
            with self.subTest(receipt_version=version),self.prepared() as args:
                root,manager,_,request,_,_,current,displaced,saved=args
                history=AudioTakeHistory(root)
                with history._locked() as document:
                    record=next(row for row in document['records'] if row['version']==saved['version'])
                    legacy=self.legacy_receipt(manager,record['captured'][KEY],version)
                    record['captured'][KEY]=legacy;history._save(document)
                self.assertEqual(legacy['version'],version)
                self.assertIsNotNone(validate_take_publication({'uid':record['uid'],
                    'audio_revision':record['audio_revision'],KEY:legacy}))
                with patch('synthesis_recovery_serving.capture_native_custom_serving_identity',
                           return_value=changed):
                    with self.assertRaisesRegex(ValueError,'native execution dependencies differ'):
                        restore_editor_take(manager,0,request,capture_restore_target(manager,0,request))
                self.assertEqual((root/current['audio_path']).read_bytes(),displaced)
                self.assertEqual(len([row for row in AudioTakeHistory(root).list(uid=current['uid'])['records']
                    if row['sha256']==saved['sha256']]),1)

    @unittest.skipUnless(is_synthesis_workspace_supported(), 'Registered restore staging requires durable directory storage')
    def test_tampered_or_malformed_receipt_seed_refuses_without_replacing_audio(self):
        for seed,reason in ((44,'voice or seed'),('forty-two','needs inspection')):
            with self.subTest(seed=seed),self.prepared() as args:
                root,manager,_,request,_,_,current,displaced,saved=args
                history=AudioTakeHistory(root)
                with history._locked() as document:
                    record=next(row for row in document['records'] if row['version']==saved['version'])
                    record['captured'][KEY]['seed']=seed
                    history._save(document)
                with self.assertRaisesRegex(ValueError,reason):
                    restore_editor_take(manager,0,request,capture_restore_target(manager,0,request))
                self.assertEqual((root/current['audio_path']).read_bytes(),displaced)
                self.assertEqual(manager.load_chunks()[0]['audio_revision'],current['audio_revision'])

    @unittest.skipUnless(is_synthesis_workspace_supported(), 'Registered restore staging requires durable directory storage')
    def test_unknown_receipt_version_refuses_with_distinct_audition_only_reason(self):
        with self.prepared() as args:
            root,manager,_,request,_,_,current,displaced,saved=args
            history=AudioTakeHistory(root)
            with history._locked() as document:
                record=next(row for row in document['records'] if row['version']==saved['version'])
                record['captured'][KEY]['version']=4
                history._save(document)
            with patch.object(manager,'get_engine',side_effect=AssertionError('unknown version loaded engine')), \
                    self.assertRaisesRegex(ValueError,'unsupported receipt version'):
                capture_restore_target(manager,0,request)
            self.assertEqual((root/current['audio_path']).read_bytes(),displaced)
            listed=[row for row in history.list(uid=current['uid'])['records'] if row['sha256']==saved['sha256']]
            self.assertEqual(len(listed),1)
            self.assertFalse(listed[0]['has_restore_evidence'])

    @unittest.skipUnless(is_synthesis_workspace_supported(), 'Registered restore staging requires durable directory storage')
    def test_clone_reference_and_lora_adapter_mismatch_refuse(self):
        for category,field in (('clone','ref_audio'),('lora','adapter_path')):
            with self.subTest(category=category),self.prepared(category=category) as args:
                root,manager,_,request,_,_,current,displaced,_=args
                voices=manager.get_voice_config_for_update()
                changed=dict(voices['NARRATOR']);changed[field]=str(root/'different-asset')
                Path(manager.voice_config_path).write_text(json.dumps({'NARRATOR':changed}))
                with self.assertRaisesRegex(ValueError,'voice or seed'):
                    restore_editor_take(manager,0,request,capture_restore_target(manager,0,request))
                self.assertEqual((root/current['audio_path']).read_bytes(),displaced)

    @unittest.skipUnless(is_synthesis_workspace_supported(), 'Registered restore staging requires durable directory storage')
    def test_clone_and_lora_publication_kind_restore_and_cross_kind_refusal(self):
        # Real PCM/render/receipt/archive/publication path, declared CPU serving
        # identity only. This does not qualify native inference or voice quality.
        for category in ('clone','lora'):
            for journal in (False,True):
                with self.subTest(category=category,journal=journal), self.prepared(journal,category=category) as args:
                    root,manager,_,request,origin,original,current,displaced,saved=args
                    kind='native_'+category+'_windows_v1'
                    self.assertEqual(origin[KEY]['kind'],kind)
                    history=AudioTakeHistory(root)
                    with history._locked() as document:
                        record=next(r for r in document['records'] if r['version']==saved['version'])
                        record['captured'][KEY]['kind']='native_custom_windows_v1'
                        history._save(document)
                    expected=capture_restore_target(manager,0,request)
                    with self.assertRaisesRegex(ValueError,'voice or seed'):
                        restore_editor_take(manager,0,request,expected)
                    self.assertEqual((root/current['audio_path']).read_bytes(),displaced)
                    self.assertEqual(manager.load_chunks()[0]['audio_revision'],current['audio_revision'])
                    with history._locked() as document:
                        record=next(r for r in document['records'] if r['version']==saved['version'])
                        record['captured'][KEY]['kind']=kind
                        history._save(document)
                    restored=restore_editor_take(manager,0,request,capture_restore_target(manager,0,request))
                    self.assertEqual((root/restored['audio_path']).read_bytes(),original)
                    self.assertEqual(restored[KEY],origin[KEY])
                    self.assertEqual(restored['text'],current['text'])
                    with history._locked() as document:
                        displaced_record=next(r for r in document['records'] if r['audio_revision']==current['audio_revision'])
                        self.assertEqual((root/'take_history'/f"{displaced_record['version']}{displaced_record['suffix']}").read_bytes(),displaced)

    @unittest.skipUnless(is_synthesis_workspace_supported(), 'Registered restore staging requires durable directory storage')
    def test_failed_final_metadata_keeps_displaced_bytes_revision_and_take(self):
        for journal in (False,True):
            with self.subTest(journal=journal),self.prepared(journal) as args:
                root,manager,_,request,_,_,current,displaced,_=args
                expected=capture_restore_target(manager,0,request)
                target,method=(manager._get_status_journal_locked(),'_append') if journal else (manager,'_save_chunks_locked')
                write=getattr(target,method)
                def fail(*args,**kwargs):
                    data=args[0].get('changes',{}) if journal else args[0][0]
                    if data.get(KEY) is not None:raise OSError('restore metadata refused')
                    return write(*args,**kwargs)
                with patch.object(target,method,side_effect=fail),self.assertRaisesRegex(OSError,'restore metadata refused'):
                    restore_editor_take(manager,0,request,expected)
                row=manager.load_chunks()[0]
                for field in ('audio_path','audio_revision','take'):self.assertEqual(row[field],current[field])
                self.assertEqual((root/row['audio_path']).read_bytes(),displaced)

    @unittest.skipUnless(is_synthesis_workspace_supported() and hasattr(os, 'fork'),
                         'Registered restore staging requires durable directory storage')
    def test_actual_process_death_during_restore_keeps_one_coherent_selection_and_retries(self):
        # A forked child inherits the fixture's owner, engine and serving patches,
        # restores, and dies with os._exit at one durable boundary; the parent then
        # reads the book with a newly loaded manager, so no cache of the dead
        # writer can act as proof, and retries the restore from that state.
        import project
        from project import ProjectManager
        from take_retention import KEY as RETAINED
        boundaries = (('displaced-hold', 81), ('slot-install', 82), ('selected-metadata', 83))
        for journal in (False, True):
            for boundary, code in boundaries:
                with self.subTest(journal=journal, boundary=boundary), self.prepared(journal) as args:
                    root, manager, engine, request, origin, original, current, displaced, saved = args
                    expected = capture_restore_target(manager, 0, request)
                    pid = os.fork()
                    if pid == 0:
                        try:
                            update = manager._update_chunk_fields_by_uid
                            def commit(*a, **kw):
                                result = update(*a, **kw)
                                if result is not None:
                                    if boundary == 'displaced-hold' and (kw.get(RETAINED) or {}).get('archive'):
                                        os._exit(81)
                                    if boundary == 'selected-metadata' and kw.get(KEY) is not None:
                                        os._exit(83)
                                return result
                            publish = project.publish_audio_output
                            def install(source, target, *a, **kw):
                                result = publish(source, target, *a, **kw)
                                if boundary == 'slot-install' and '.slot-' in str(target):
                                    os._exit(82)
                                return result
                            with patch.object(manager, '_update_chunk_fields_by_uid', side_effect=commit), \
                                    patch('project.publish_audio_output', side_effect=install):
                                restore_editor_take(manager, 0, request, expected)
                            os._exit(97)  # completed without reaching the boundary
                        except BaseException:
                            os._exit(98)
                    for _ in range(600):
                        done, status = os.waitpid(pid, os.WNOHANG)
                        if done:
                            break
                        time.sleep(.1)
                    else:
                        os.kill(pid, signal.SIGKILL)
                        os.waitpid(pid, 0)
                        self.fail(f'restore child hung before {boundary}')
                    self.assertEqual(os.waitstatus_to_exitcode(status), code)
                    recovered = ProjectManager(str(root))
                    if journal:
                        active = recovered._get_status_journal_locked()
                        active.ensure_writable()
                        recovered._active_journal_identity = copy.deepcopy(active.book_identity)
                    row = recovered.load_chunks()[0]
                    if boundary == 'selected-metadata':
                        # Committed: the restored take and its proof, paired with its bytes.
                        self.assertEqual((row['audio_revision'], row['take']), (origin['audio_revision'], origin['take']))
                        self.assertEqual(row[KEY], origin[KEY])
                        self.assertEqual((root/row['audio_path']).read_bytes(), original)
                        continue
                    # Not committed: the displaced take is still selected, with its own bytes.
                    for field in ('audio_path', 'audio_revision', 'take'):
                        self.assertEqual(row[field], current[field])
                    self.assertEqual((root/row['audio_path']).read_bytes(), displaced)
                    with AudioTakeHistory(root)._locked() as document:
                        self.assertEqual(next(record for record in document['records']
                            if record['version'] == saved['version']), saved)
                    retry = SimpleNamespace(**vars(request))
                    with patch.object(recovered, 'get_engine', return_value=engine):
                        row = restore_editor_take(recovered, 0, retry, capture_restore_target(recovered, 0, retry))
                    self.assertEqual((row['audio_revision'], row['take']), (origin['audio_revision'], origin['take']))
                    self.assertEqual((root/row['audio_path']).read_bytes(), original)
                    with AudioTakeHistory(root)._locked() as document:
                        held = [record for record in document['records']
                                if record['audio_revision'] == current['audio_revision']]
                    self.assertEqual(len(held), 1)
                    self.assertEqual((root/'take_history'/f"{held[0]['version']}{held[0]['suffix']}").read_bytes(),
                                     displaced)

    @unittest.skipUnless(is_synthesis_workspace_supported(), 'Registered restore staging requires durable directory storage')
    def test_restore_request_matches_generation_with_delivery_cues_and_style(self):
        from take_restoration import _get_matching_request
        from speech_policy import SUNG_HINT
        from speech_text import get_prelexicon_speech_normalization
        from pronunciation import get_occurrence_pronunciation_candidates, ensure_occurrence_pronunciation_context
        from project import get_pronunciation_render_context
        text='♪ Original synthetic words. ♪'
        anchor=get_occurrence_pronunciation_candidates(
            get_prelexicon_speech_normalization(text)['text'],'line',text,'Original')['candidates'][0]
        rule={**{key:value for key,value in anchor.items() if key not in ('before','after')},
              'id':'fixture-rule','state':'approved','replacement':'Careful',
              'restrictions':{'speaker':'NARRATOR','engine_mode':'local'}}
        for category in ('custom', 'clone', 'lora'):
            with self.subTest(category=category), self.prepared(category=category,
                    chunk_changes={'text':text,'instruct':'Carefully.','pronunciation_rules':[rule]}) as args:
                root,manager,engine,_,origin,_,current,_,_=args
                # Observe the real public preparation and dispatch, stopping at
                # the native window boundary before any model or GPU work.
                voices=manager.get_voice_config_for_update()
                selected=manager.get_chunk_render_voice_config(voices,'NARRATOR',origin,0)
                with ensure_occurrence_pronunciation_context(origin,get_pronunciation_render_context(
                        voices,origin,0,engine.get_model_settings())), \
                        patch.object(engine,'_render_synthesis_windows',return_value=True) as render:
                    self.assertTrue(engine.generate_voice(origin['text'],origin['instruct'],
                        'NARRATOR',selected,str(root/'unused.wav')))
                self.assertEqual(render.call_args.args[0],'Careful synthetic words.')
                generated_request=render.call_args.kwargs['recovery_request']
                candidate={**current,'take':origin['take']}
                restored_request,plan=_get_matching_request(manager,engine,0,candidate,origin[KEY])
                self.assertEqual(restored_request,generated_request)
                self.assertEqual(plan.text_sha256,hashlib.sha256(render.call_args.args[0].encode('utf-8')).hexdigest())
                if category!='clone':
                    self.assertIn('Carefully.',restored_request.instruct)
                    self.assertEqual(restored_request.instruct.count(SUNG_HINT),1)
                if category=='lora':
                    self.assertTrue(restored_request.instruct.endswith('quietly'))
                self.assertEqual(manager.load_chunks()[0]['text'],origin['text'])

    @unittest.skipUnless(is_synthesis_workspace_supported(), 'Registered restore staging requires durable directory storage')
    def test_native_request_asset_errors_preserve_selected_audio(self):
        import tts
        for category in ('clone', 'lora'):
            with self.subTest(category=category), self.prepared(category=category) as args:
                root,manager,_,request,_,_,current,displaced,_=args
                expected=capture_restore_target(manager,0,request)
                for error in (PermissionError('/private/asset'), TypeError('invalid path'), KeyError('ref_text'),
                              ValueError('adapter publication recovery is required: /private/asset')):
                    with self.subTest(error=type(error).__name__), \
                            patch('tts.get_'+category+'_voice_request',side_effect=error) as failed_request, \
                            patch.dict(tts._RAW_RECOVERY_FUNCTIONS,{'get_'+category+'_voice_request':failed_request}), \
                            self.assertRaisesRegex(ValueError,'Current voice assets are unavailable') as caught:
                        restore_editor_take(manager,0,request,expected)
                    self.assertNotIn('/private/asset',str(caught.exception))
                    self.assertEqual((root/current['audio_path']).read_bytes(),displaced)
                    row=manager.load_chunks()[0]
                    self.assertEqual(row['audio_revision'],current['audio_revision'])
                    self.assertEqual(row['take'],current['take'])

    def test_stale_current_counter_or_path_is_refused_without_loading_engine(self):
        with self.prepared() as args:
            _,manager,_,request,_,_,_,_,_=args
            with patch.object(manager,'get_engine',side_effect=AssertionError('stale restore loaded engine')):
                for field,value in (('expected_take',999),('expected_audio_path',None),
                                    ('expected_uid','other'),('expected_audio_revision','old')):
                    changed=SimpleNamespace(**{**vars(request),field:value})
                    with self.subTest(field=field),self.assertRaises(ValueError):
                        capture_restore_target(manager,0,changed)

    def test_unsupported_workspace_host_refuses_before_engine_or_archive_mutation(self):
        with self.prepared() as args:
            root,manager,_,request,_,_,current,displaced,_=args
            raw=(root/'take_history/manifest.json').read_bytes()
            with patch('synthesis_workspace.is_synthesis_workspace_supported',return_value=False), \
                    patch.object(manager,'get_engine',side_effect=AssertionError('unsupported restore loaded engine')), \
                    self.assertRaisesRegex(ValueError,'not qualified on this host'):
                restore_editor_take(manager,0,request,current)
            self.assertEqual((root/'take_history/manifest.json').read_bytes(),raw)
            self.assertEqual((root/current['audio_path']).read_bytes(),displaced)

    @unittest.skipUnless(is_synthesis_workspace_supported(), 'Registered restore staging requires durable directory storage')
    def test_changed_dependencies_and_corrupt_saved_bindings_never_replace_selected_audio(self):
        cases=('inputs','voice','model','pronunciation','recipe','speech','serving','synthesis')
        for journal in (False,True):
            for case in cases:
                with self.subTest(journal=journal,case=case),self.prepared(journal) as args,ExitStack() as stack:
                    root,manager,engine,request,_,_,current,displaced,saved=args
                    if case=='voice':
                        # Identity change still refuses; a seed-only change is
                        # bound by the proven seed in the receipt instead.
                        Path(manager.voice_config_path).write_text(json.dumps(
                            {'NARRATOR':{'type':'custom','voice':'Emma','seed':42}}))
                    elif case=='model':
                        engine._max_new_tokens=257
                        config=json.loads(Path(manager.config_path).read_text())
                        config['tts']['max_new_tokens']=257
                        Path(manager.config_path).write_text(json.dumps(config));manager.invalidate_config_cache()
                    elif case=='pronunciation':
                        lexicon=root/'changed-pronunciation.json'
                        lexicon.write_text(json.dumps({'Original':'Alternate'}))
                        stack.enter_context(patch('pronunciation.DEFAULT_PATH',str(lexicon)))
                        stack.enter_context(patch('pronunciation.get_pronunciation_path',return_value=str(lexicon)))
                    elif case in ('inputs','recipe','speech','synthesis'):
                        history=AudioTakeHistory(root)
                        with history._locked() as document:
                            row=next(row for row in document['records'] if row['version']==saved['version'])
                            if case=='inputs':row['captured']['generation_inputs']['text']='Changed authored words.'
                            elif case=='recipe':row['captured'][KEY]['dependencies']['recipe_sha256']='f'*64
                            elif case=='speech':row['captured'][KEY]['speech_sha256']='f'*64
                            else:row['captured']['synthesis_receipt']['output_frames']+=1
                            history._save(document)
                    identity=NativeRecoveryServingIdentity(('f' if case=='serving' else 'b')*64,'c'*64,'d'*64)
                    capture=stack.enter_context(patch(
                        'synthesis_recovery_serving.capture_native_custom_serving_identity',return_value=identity))
                    with self.assertRaises(ValueError):restore_editor_take(manager,0,request,current)
                    self.assertEqual(capture.call_count,1 if case=='serving' else 0)
                    row=manager.load_chunks()[0]
                    for field in ('audio_path','audio_revision','take','text','speaker','instruct'):
                        self.assertEqual(row.get(field),current.get(field))
                    self.assertEqual((root/row['audio_path']).read_bytes(),displaced)

    @unittest.skipUnless(is_synthesis_workspace_supported(), 'Registered restore staging requires durable directory storage')
    def test_capacity_refuses_before_loading_engine(self):
        with self.prepared() as args:
            root,manager,_,request,_,_,current,displaced,_=args
            with AudioTakeHistory(root)._locked() as document:count=len(document['records'])
            with patch('audio_take_history.MAX_RECORDS',count), \
                    patch.object(manager,'get_engine',side_effect=AssertionError('full archive loaded engine')), \
                    self.assertRaisesRegex(ValueError,'full'):
                restore_editor_take(manager,0,request,current)
            row=manager.load_chunks()[0]
            self.assertEqual(row['audio_path'],current['audio_path'])
            self.assertEqual((root/row['audio_path']).read_bytes(),displaced)

    @unittest.skipUnless(is_synthesis_workspace_supported(), 'Registered restore staging requires durable directory storage')
    def test_edits_during_native_initialization_are_preserved(self):
        for field,value in (('take',4),('text','Changed synthetic words.')):
            with self.subTest(field=field),self.prepared() as args:
                root,manager,_,request,_,_,current,displaced,_=args
                def edit(*args,**kwargs):
                    manager.update_chunk(0,{field:value})
                    return NativeRecoveryServingIdentity('b'*64,'c'*64,'d'*64)
                with patch('synthesis_recovery_serving.capture_native_custom_serving_identity',side_effect=edit), \
                        self.assertRaisesRegex(ValueError,'line or take changed'):
                    restore_editor_take(manager,0,request,current)
                row=manager.load_chunks()[0]
                self.assertEqual(row[field],value)
                self.assertIsNone(row['audio_path'])
                self.assertEqual((root/current['audio_path']).read_bytes(),displaced)

    @unittest.skipUnless(is_synthesis_workspace_supported(), 'Registered restore staging requires durable directory storage')
    def test_shared_pronunciation_save_before_final_admission_refuses_even_with_inherited_snapshot(self):
        from routers.pronunciation_panel import (PronunciationSave, get_pronunciation_document,
                                                 save_pronunciation_document)
        import pronunciation
        for journal in (False,True):
            with self.subTest(journal=journal),self.prepared(journal) as args:
                root,manager,_,request,_,_,current,displaced,_=args
                lexicon=root/'shared-pronunciation.json';lexicon.write_text('{}')
                verify=AudioTakeHistory.verify_retained
                def save_before_final(history,*args,**kwargs):
                    result=verify(history,*args,**kwargs)
                    _,snapshot=get_pronunciation_document()
                    save_pronunciation_document(PronunciationSave(
                        names={'Original':'Different'},revision=snapshot['revision']))
                    return result
                with patch.object(pronunciation,'DEFAULT_PATH',str(lexicon)), \
                        patch.object(pronunciation,'get_pronunciation_path',return_value=str(lexicon)), \
                        pronunciation.ensure_pronunciation_audition({}), \
                        patch.object(AudioTakeHistory,'verify_retained',save_before_final), \
                        self.assertRaisesRegex(ValueError,'pronunciation or synthesis windows'):
                    restore_editor_take(manager,0,request,current)
                row=manager.load_chunks()[0]
                for field in ('take','audio_revision','audio_path'):self.assertEqual(row[field],current[field])
                self.assertEqual((root/row['audio_path']).read_bytes(),displaced)

    @unittest.skipUnless(is_synthesis_workspace_supported(), 'Registered restore staging requires durable directory storage')
    def test_later_shared_pronunciation_saver_waits_for_selection_without_holding_owner(self):
        from routers.pronunciation_panel import (PronunciationSave, get_pronunciation_document,
                                                 save_pronunciation_document)
        from utils import file_lock
        import pronunciation
        for journal in (False,True):
            with self.subTest(journal=journal),self.prepared(journal) as args:
                root,manager,_,request,_,original,current,_,_=args
                lexicon=root/'shared-pronunciation.json';lexicon.write_text('{}')
                attempted=threading.Event();finished=threading.Event();errors=[];threads=[];calls=[]
                real_lock=file_lock
                def tracked_lock(path,*args,**kwargs):
                    if path != pronunciation.get_pronunciation_path():errors.append(AssertionError('lexicon lock path diverged from resolver'))
                    if threading.current_thread() is not threading.main_thread():attempted.set()
                    return real_lock(path,*args,**kwargs)
                def save():
                    try:
                        _,snapshot=get_pronunciation_document()
                        save_pronunciation_document(PronunciationSave(
                            names={'Original':'Different'},revision=snapshot['revision']))
                    except BaseException as error:errors.append(error)
                    finally:finished.set()
                def identity(*args,**kwargs):
                    calls.append(1)
                    if len(calls)==2:
                        thread=threading.Thread(target=save);threads.append(thread);thread.start()
                        self.assertTrue(attempted.wait(2),'shared saver never attempted admission')
                        self.assertFalse(finished.is_set(),'shared saver passed final restore admission')
                        # This real nonreentrant fixture callback would time out
                        # if the final native capture retained the owner mutex.
                        from audio_generation_owner import ensure_audio_generation_active
                        ensure_audio_generation_active()
                    return NativeRecoveryServingIdentity('b'*64,'c'*64,'d'*64)
                with patch.object(pronunciation,'DEFAULT_PATH',str(lexicon)), \
                        patch.object(pronunciation,'get_pronunciation_path',return_value=str(lexicon)), \
                        patch('routers.pronunciation_panel.file_lock',side_effect=tracked_lock), \
                        patch('synthesis_recovery_serving.capture_native_custom_serving_identity',side_effect=identity):
                    try:
                        row=restore_editor_take(manager,0,request,current)
                    finally:
                        for thread in threads:thread.join(3)
                    self.assertTrue(finished.is_set());self.assertEqual(errors,[])
                    self.assertEqual((root/row['audio_path']).read_bytes(),original)
                    self.assertEqual(get_pronunciation_document()[1]['names'],{'Original':'Different'})

    @unittest.skipUnless(is_synthesis_workspace_supported(), 'Registered restore staging requires durable directory storage')
    def test_saved_speech_evidence_rebinds_only_verified_installed_file_version(self):
        from speech_verification_receipt import (get_speech_verification_receipt,
                                                 get_current_speech_verification_receipt)
        from tests.test_speech_verification_receipt import get_report
        for journal in (False,True):
            for case in ('valid','confirmed_difference','wrong_audio','wrong_speech','malformed'):
                with self.subTest(journal=journal,case=case),self.prepared(journal) as args:
                    root,manager,_,request,origin,original,current,displaced,saved=args
                    source=root/'take_history'/f"{saved['version']}{saved['suffix']}"
                    text=origin['text'] if case!='wrong_speech' else 'Unrelated synthetic words.'
                    report=get_report(source,text,text if case!='confirmed_difference' else 'Original.',
                        status='no_content_candidate' if case!='confirmed_difference' else 'corroborated_content_difference')
                    receipt=get_speech_verification_receipt(report,origin,request.expected_book_token,
                        origin['audio_revision'],dict(text=text,language='English',provenance='declared_cpu_fixture'))
                    receipt['audio_file_version']=[1,2,3,4]
                    if case=='wrong_audio':receipt['audio']['sha256']='f'*64
                    if case=='malformed':receipt['status']='passed'
                    history=AudioTakeHistory(root)
                    with history._locked() as document:
                        record=next(row for row in document['records'] if row['version']==saved['version'])
                        record['captured']['speech_verification']=copy.deepcopy(receipt);history._save(document)
                    if case=='valid':
                        row=restore_editor_take(manager,0,request,current)
                        restored=row['speech_verification'];info=(root/row['audio_path']).stat()
                        self.assertEqual(restored['audio_file_version'],
                            [info.st_dev,info.st_ino,info.st_size,info.st_mtime_ns,info.st_ctime_ns])
                        self.assertEqual({**restored,'audio_file_version':[1,2,3,4]},receipt)
                        self.assertIsNotNone(get_current_speech_verification_receipt(row,request.expected_book_token,
                            resolve_audio=lambda path:root/path))
                        self.assertEqual((root/row['audio_path']).read_bytes(),original)
                        with history._locked() as document:
                            record=next(row for row in document['records'] if row['version']==saved['version'])
                            self.assertEqual(record['captured']['speech_verification'],receipt)
                    else:
                        with patch.object(manager,'get_engine',side_effect=AssertionError('bad evidence loaded engine')), \
                                self.assertRaisesRegex(ValueError,'Saved speech evidence needs inspection'):
                            restore_editor_take(manager,0,request,current)
                        row=manager.load_chunks()[0]
                        for field in ('take','audio_revision','audio_path'):self.assertEqual(row[field],current[field])
                        self.assertEqual((root/row['audio_path']).read_bytes(),displaced)

    @unittest.skipUnless(is_synthesis_workspace_supported(), 'Registered restore staging requires durable directory storage')
    def test_cancelled_or_replaced_owner_at_final_capture_cannot_select(self):
        from audio_generation_owner import (AudioGenerationOwner, AudioGenerationCancelled,
                                             ensure_audio_generation_owner)
        from synthesis_workspace import SynthesisWorkspaceRegistry
        for category,journal in ((category,journal) for category in ('custom','clone','lora')
                                 for journal in (False,True)):
            for case in ('cancelled','replaced'):
                with self.subTest(category=category,journal=journal,case=case),self.prepared(journal,category=category) as args,ExitStack() as stack:
                    root,manager,_,request,_,_,current,displaced,_=args
                    active=[True];mutex=threading.Lock();calls=[]
                    @contextmanager
                    def admit(**kwargs):
                        if not mutex.acquire(timeout=.25):raise TimeoutError('restore owner mutex reentry')
                        try:
                            if not active[0] and not kwargs.get('allow_cancelled',False):raise AudioGenerationCancelled()
                            yield
                        finally:mutex.release()
                    stack.enter_context(ensure_audio_generation_owner(AudioGenerationOwner('a'*32,admit)))
                    def identity(*args,**kwargs):
                        calls.append(1)
                        if len(calls)==2:
                            if case=='cancelled':active[0]=False
                            else:stack.enter_context(ensure_audio_generation_owner(AudioGenerationOwner('f'*32,admit)))
                        return NativeRecoveryServingIdentity('b'*64,'c'*64,'d'*64)
                    with patch('synthesis_recovery_serving.capture_native_'+category+'_serving_identity',side_effect=identity), \
                            self.assertRaises((AudioGenerationCancelled,ValueError)):
                        restore_editor_take(manager,0,request,current)
                    active[0]=True
                    row=manager.load_chunks()[0]
                    for field in ('take','audio_revision','audio_path'):self.assertEqual(row[field],current[field])
                    self.assertEqual((root/row['audio_path']).read_bytes(),displaced)
                    with SynthesisWorkspaceRegistry(root) as registry:self.assertEqual(registry.body['rows'],{})

    @unittest.skipUnless(is_synthesis_workspace_supported(), 'Registered restore staging requires durable directory storage')
    def test_real_encoded_formats_restore_identical_bytes_with_original_suffix_and_shape(self):
        import soundfile as sf
        from synthesis_workspace import SynthesisWorkspaceRegistry
        for journal in (False,True):
            for suffix in ('.mp3','.flac','.ogg'):
                with self.subTest(journal=journal,suffix=suffix),self.prepared(journal,suffix) as args:
                    root,manager,_,request,origin,original,current,displaced,_=args
                    restored=restore_editor_take(manager,0,request,current)
                    path=root/restored['audio_path']
                    self.assertEqual(path.suffix,suffix)
                    self.assertEqual(path.read_bytes(),original)
                    self.assertEqual(restored[KEY],origin[KEY])
                    info=sf.info(path)
                    self.assertEqual({key:restored[KEY]['audio'][key] for key in ('frames','sample_rate','channels')},
                        dict(frames=info.frames,sample_rate=info.samplerate,channels=info.channels))
                    with AudioTakeHistory(root)._locked() as document:
                        record=next(row for row in document['records'] if row['audio_revision']==current['audio_revision'])
                        self.assertEqual((root/'take_history'/f"{record['version']}{record['suffix']}").read_bytes(),displaced)
                    with SynthesisWorkspaceRegistry(root) as registry:self.assertEqual(registry.body['rows'],{})

    @unittest.skipUnless(is_synthesis_workspace_supported(), 'Registered restore staging requires durable directory storage')
    def test_late_original_timing_result_cannot_attach_after_distinct_take_and_restore(self):
        from editor_word_timing import publish_word_timing, get_timing_cache_path
        for journal in (False,True):
            with self.subTest(journal=journal),ExitStack() as stack:
                entered=threading.Event();release=threading.Event();threads=[];errors=[];heard=[]
                def render(audio,runtime,text,cancel,directory,release=release):
                    heard.append(Path(audio).read_bytes());entered.set()
                    if not release.wait(HANG_SECONDS):raise TimeoutError('timing fixture never released')
                    return dict(display_text=text,spans=[],duration=.3,notice='Declared timing fixture',
                                provider='declared_cpu_fixture',language='en')
                stack.enter_context(patch('editor_word_timing.render_word_timing',side_effect=render))
                def start(root,manager,origin):
                    runtime={key:str(root/key) for key in ('binary','model')}
                    for path in runtime.values():Path(path).write_bytes(b'declared timing provider fixture')
                    stack.enter_context(patch('cpu_asr_scratch.get_cpu_asr_scratch_parent',return_value=root))
                    request=SimpleNamespace(expected_book_token=get_book_operation_token(root),
                        expected_uid=origin['uid'],expected_audio_revision=origin['audio_revision'])
                    def run():
                        try:publish_word_timing(manager,0,request,runtime,lambda *args:None,lambda:False)
                        except BaseException as error:errors.append(error)
                    thread=threading.Thread(target=run);threads.append(thread);thread.start()
                    self.assertTrue(entered.wait(3),'timing never captured original take')
                try:
                    with self.prepared(journal,before_retake=start) as args:
                        root,manager,_,request,origin,original,current,displaced,_=args
                        self.assertEqual(heard,[original]);self.assertNotEqual(original,displaced)
                        restored=restore_editor_take(manager,0,request,current)
                        self.assertEqual(restored['audio_revision'],origin['audio_revision'])
                        self.assertEqual((root/restored['audio_path']).read_bytes(),original)
                        self.assertNotEqual(restored['audio_path'],origin['audio_path'])
                        release.set()
                        for thread in threads:thread.join(3)
                        self.assertFalse(any(thread.is_alive() for thread in threads))
                        self.assertEqual(len(errors),1)
                        self.assertIsInstance(errors[0],ValueError)
                        self.assertIn('changed',str(errors[0]))
                        self.assertFalse(get_timing_cache_path(manager,request.expected_book_token,request.expected_uid).exists())
                        self.assertEqual(manager.get_saved_chunks()[0]['audio_path'],restored['audio_path'])
                finally:
                    release.set()
                    for thread in threads:thread.join(3)

    @unittest.skipUnless(is_synthesis_workspace_supported(), 'Registered restore staging requires durable directory storage')
    def test_protected_source_can_restore_but_deleted_legacy_and_unproven_sources_refuse_cheaply(self):
        for journal in (False,True):
            for case in ('protected','deleted','legacy','unproven'):
                with self.subTest(journal=journal,case=case),self.prepared(journal) as args:
                    root,manager,_,request,_,original,current,displaced,saved=args
                    history=AudioTakeHistory(root)
                    with history._locked() as document:
                        record=next(row for row in document['records'] if row['version']==saved['version'])
                        if case=='protected':record['protected']=True
                        elif case=='deleted':record['state']='deleted'
                        elif case=='legacy':document['version']=1
                        else:record['captured'][KEY]=None
                        history._save(document)
                    if case=='protected':
                        restored=restore_editor_take(manager,0,request,capture_restore_target(manager,0,request))
                        self.assertEqual((root/restored['audio_path']).read_bytes(),original)
                        with history._locked() as document:
                            self.assertTrue(next(row for row in document['records'] if row['version']==saved['version'])['protected'])
                    else:
                        with patch.object(manager,'get_engine',side_effect=AssertionError('ineligible archive loaded engine')), \
                                self.assertRaises(ValueError):capture_restore_target(manager,0,request)
                        row=manager.get_saved_chunks()[0]
                        for field in ('take','audio_revision','audio_path'):self.assertEqual(row[field],current[field])
                        self.assertEqual((root/row['audio_path']).read_bytes(),displaced)

    @unittest.skipUnless(is_synthesis_workspace_supported(), 'Registered restore staging requires durable directory storage')
    def test_source_replacement_links_and_stage_aliases_refuse_without_overwriting_current_or_outside_bytes(self):
        import os
        import shutil
        import sys
        import tempfile
        import project
        from synthesis_workspace import SynthesisWorkspaceRegistry
        for journal in (False,True):
            for case in ('source_changed','source_replaced','source_hardlink','stage_symlink','stage_hardlink'):
                with self.subTest(journal=journal,case=case),self.prepared(journal) as args:
                    root,manager,_,request,_,_,current,displaced,saved=args
                    source=root/'take_history'/f"{saved['version']}{saved['suffix']}"
                    outside=root/'preserved-outside.wav';outside.write_bytes(displaced)
                    create=SynthesisWorkspaceRegistry.create_encoded_parent
                    def change(registry,name,suffix):
                        fd=create(registry,name,suffix)
                        if case=='source_changed':
                            with source.open('ab') as stream:stream.write(b'changed')
                        elif case=='source_replaced':
                            replacement=root/'replacement.wav';replacement.write_bytes(displaced);os.replace(replacement,source)
                        elif case=='source_hardlink':os.link(source,root/'source-hardlink.wav')
                        else:
                            from synthesis_workspace import DIRECTORY
                            path=root/DIRECTORY/name/('assembled-parent'+suffix)
                            path.unlink()
                            if case=='stage_symlink':path.symlink_to(outside)
                            else:os.link(outside,path)
                        return fd
                    with patch.object(SynthesisWorkspaceRegistry,'create_encoded_parent',change), \
                            self.assertRaises((ValueError,OSError)):
                        restore_editor_take(manager,0,request,current)
                    row=manager.get_saved_chunks()[0]
                    for field in ('take','audio_revision','audio_path'):self.assertEqual(row[field],current[field])
                    self.assertEqual((root/row['audio_path']).read_bytes(),displaced)
                    self.assertEqual(outside.read_bytes(),displaced)

        # Qualify the existing shared restore guards rather than changing the
        # protocol used by all four saved formats. A copied registry retains
        # the old inode identities; it cannot authorize writing in another root.
        for journal in (False,True):
            for boundary in ('registry','read'):
                with self.subTest(journal=journal,root_boundary=boundary),self.prepared(journal) as args, \
                        tempfile.TemporaryDirectory() as tmp:
                    root,manager,_,request,_,_,current,displaced,_=args
                    other=Path(tmp)/'other-book';initial_root=manager.root_dir
                    old_profile=sys.getprofile();admissions=0;changed=[];clone_before={}
                    def switch_root(frame,event,value):
                        nonlocal admissions
                        if boundary=='registry':
                            if (event!='call' or frame.f_code.co_name!='admit'
                                    or frame.f_code.co_filename!=project.__file__):return
                            admissions+=1
                            if admissions!=2:return
                        elif not (event=='return' and frame.f_code is SynthesisWorkspaceRegistry.create_encoded_parent.__code__):return
                        sys.setprofile(old_profile);shutil.copytree(root,other,symlinks=True)
                        namespace=other/'.synthesis-workspaces-v1'
                        clone_before.update({str(path.relative_to(other)):path.read_bytes()
                            for path in namespace.rglob('*') if path.is_file() and not path.is_symlink()})
                        (other/'sentinel').write_bytes(b'unrelated book');manager.root_dir=str(other);changed.append(True)
                    try:
                        sys.setprofile(switch_root)
                        with self.assertRaises((ValueError,OSError,RuntimeError)):
                            restore_editor_take(manager,0,request,current)
                    finally:sys.setprofile(old_profile);manager.root_dir=initial_root
                    self.assertEqual([True],changed)
                    row=manager.get_saved_chunks()[0]
                    for field in ('take','audio_revision','audio_path'):self.assertEqual(current[field],row[field])
                    self.assertEqual(displaced,(root/row['audio_path']).read_bytes())
                    self.assertEqual(b'unrelated book',(other/'sentinel').read_bytes())
                    for name,content in clone_before.items():self.assertEqual(content,(other/name).read_bytes())


if __name__=='__main__':unittest.main()
