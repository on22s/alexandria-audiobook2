"""Submission deadlines and actual copy-failure cleanup for external TTS."""
import tempfile
import concurrent.futures
import threading
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import soundfile as sf
import tts


class ExternalBatchDeadlineTests(unittest.TestCase):
    def engine(self):
        return tts.TTSEngine({'tts':{'mode':'external','url':'http://fixture','parallel_workers':2}})

    def test_pending_cleanup_denial_keeps_timeout_and_later_success(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp); engine = self.engine(); engine._external_timeout = .15
            release = threading.Event(); attempted = []
            old = root / 'temp_batch_0.wav'; old.write_bytes(b'prior output')
            executor = concurrent.futures.ThreadPoolExecutor(max_workers=2)
            submit = executor.submit
            futures = []
            def record_submit(*args, **kwargs):
                future = submit(*args, **kwargs)
                futures.append(future)
                return future
            remove = tts.os.remove
            def render(text, instruct, speaker, config, path, **kwargs):
                sf.write(path, np.full(240, .2), 24000, format='WAV')
                if text == '0':
                    release.wait(3)
                return True
            def deny_cleanup(path):
                if 'temp_batch_0.wav.pending.' in str(path):
                    attempted.append(str(path))
                    raise PermissionError('synthetic pending deletion denied')
                return remove(path)
            with patch.object(engine, '_external_generate_custom', side_effect=render), \
                    patch.object(engine, '_ensure_external_executor', return_value=executor), \
                    patch.object(executor, 'submit', side_effect=record_submit), \
                    patch.object(tts.os, 'remove', side_effect=deny_cleanup):
                try:
                    result = engine._external_batch(
                        [{'index': i, 'speaker': 'A', 'text': str(i)} for i in (0, 1)],
                        {'A': {'voice': 'Ryan'}}, str(root), 'custom')
                finally:
                    release.set(); executor.shutdown(wait=True)
            self.assertTrue(all(future.result()[0] for future in futures))
            self.assertEqual([1], result['completed'])
            self.assertEqual([0], [index for index, _ in result['failed']])
            self.assertIn('timed out', result['failed'][0][1])
            self.assertIn('synthetic pending deletion denied', result['failed'][0][1])
            self.assertEqual(2, len(attempted))
            self.assertIn(attempted[0], result['failed'][0][1])
            self.assertEqual(b'prior output', old.read_bytes())
            self.assertEqual(1, len(list(root.glob('*.pending.*'))))
            audio, rate = sf.read(root / 'temp_batch_1.wav')
            self.assertEqual((240, 24000), (len(audio), rate))

    def test_later_request_cannot_complete_after_its_submission_deadline(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);engine=self.engine();engine._external_timeout=.15
            release=threading.Event();done=[threading.Event(),threading.Event()]
            old=b'prior approved output'
            for index in (0,1):(root/f'temp_batch_{index}.wav').write_bytes(old)
            def render(text,instruct,speaker,config,path,endpoint=None,cancelled=None):
                index=int(text)
                try:
                    release.wait(2)
                    sf.write(path,np.full(240,.1),24000,format='WAV')
                    return True
                finally:done[index].set()
            chunks=[{'index':i,'speaker':'A','text':str(i)} for i in (0,1)]
            with patch.object(engine,'_external_generate_custom',side_effect=render):
                started=time.monotonic()
                try:result=engine._external_batch(chunks,{'A':{'voice':'Ryan'}},str(root),'custom')
                finally:
                    elapsed=time.monotonic()-started
                    outstanding=[not event.is_set() for event in done]
                    release.set()
                    self.assertTrue(all(event.wait(2) for event in done))
            # Let worker finally cleanup finish after its completion signal.
            limit=time.monotonic()+1
            while list(root.glob('*.pending.*')) and time.monotonic()<limit:time.sleep(.01)
            self.assertEqual([],result['completed'])
            self.assertEqual([0,1],[index for index,_ in result['failed']])
            self.assertGreaterEqual(elapsed,engine._external_timeout)
            self.assertEqual([True,True],outstanding)
            for failed_index,message in result['failed']:
                self.assertIn('timed out',message)
            for index in (0,1):self.assertEqual(old,(root/f'temp_batch_{index}.wav').read_bytes())
            self.assertEqual([],list(root.glob('*.pending.*')))

    def test_completed_in_time_later_request_survives_an_earlier_timeout(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);engine=self.engine();engine._external_timeout=.15
            clock=[0.0]
            timeouts=[]
            class RecordedFuture(concurrent.futures.Future):
                def result(self, timeout=None):
                    timeouts.append(timeout)
                    return super().result(timeout=timeout)
            class EarlierTimeout(concurrent.futures.Future):
                def result(self, timeout=None):
                    timeouts.append(timeout)
                    clock[0]=.2
                    raise concurrent.futures.TimeoutError()
            earlier=EarlierTimeout()
            later=RecordedFuture()
            def render(text,instruct,speaker,config,path,endpoint=None,cancelled=None):
                sf.write(path,np.full(240,.1),24000,format='WAV')
                return True
            def submit(callback,chunk,*args):
                if chunk['index']==0:
                    return earlier
                # Complete the real audio write before the first wait expires,
                # independent of CPU scheduling or filesystem latency in CI.
                clock[0]=.05
                later.set_result(callback(chunk,*args))
                return later
            executor=SimpleNamespace(submit=submit,shutdown=lambda **kwargs:None)
            chunks=[{'index':i,'speaker':'A','text':str(i)} for i in (0,1)]
            with patch.object(engine,'_external_generate_custom',side_effect=render), \
                    patch.object(engine, '_ensure_external_executor', return_value=executor), \
                    patch('time.monotonic',side_effect=lambda:clock[0]):
                result=engine._external_batch(chunks,{'A':{'voice':'Ryan'}},str(root),'custom')
            self.assertGreater(clock[0],engine._external_timeout)
            self.assertEqual([engine._external_timeout-.05,0],timeouts)
            self.assertTrue(earlier.cancelled())
            self.assertLess(later.result()[1],engine._external_timeout)
            self.assertEqual([1],result['completed'],result);self.assertEqual([0],[i for i,_ in result['failed']])
            audio,rate=sf.read(root/'temp_batch_1.wav');self.assertEqual(24000,rate);self.assertEqual(240,len(audio))

    def test_completion_timestamp_rejects_a_late_success_even_if_its_future_is_done(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);engine=self.engine();engine._external_timeout=.15
            clock=[0.0]
            def render(text,instruct,speaker,config,path,endpoint=None,cancelled=None):
                sf.write(path,np.full(240,.1),24000,format='WAV')
                if text=='1':clock[0]=.26
                return True
            def submit(callback,chunk,*args):
                future=concurrent.futures.Future()
                # Both futures are done before publication, but the second
                # completion is recorded after its submission deadline.
                clock[0]=.05
                future.set_result(callback(chunk,*args))
                return future
            executor=SimpleNamespace(submit=submit,shutdown=lambda **kwargs:None)
            with patch.object(engine,'_external_generate_custom',side_effect=render), \
                    patch.object(engine, '_ensure_external_executor', return_value=executor), \
                    patch('time.monotonic',side_effect=lambda:clock[0]):
                result=engine._external_batch([{'index':i,'speaker':'A','text':str(i)} for i in (0,1)],{'A':{'voice':'Ryan'}},str(root),'custom')
            self.assertEqual([0],result['completed']);self.assertEqual([1],[i for i,_ in result['failed']])
            self.assertIn('timed out',result['failed'][0][1])
            self.assertTrue((root/'temp_batch_0.wav').exists());self.assertFalse((root/'temp_batch_1.wav').exists())
            self.assertEqual([],list(root.glob('*.pending.*')))

    def test_actual_partial_copy_failure_cleans_all_private_files_and_preserves_published_audio(self):
        real_fdopen=tts.os.fdopen
        class _FailingStagingWriter:
            def __init__(self,handle,recorded):
                self._handle=handle
                self._recorded=recorded
            def __enter__(self):
                return self
            def __exit__(self,*args):
                return self._handle.__exit__(*args)
            def write(self,chunk):
                self._recorded.append(len(chunk))
                self._handle.write(chunk[:16])
                self._handle.flush()
                raise OSError('fixture disk full')
        for kind in ('custom','clone'):
            with self.subTest(kind=kind),tempfile.TemporaryDirectory() as tmp:
                root=Path(tmp);source=root/'source.wav';sf.write(source,np.full(240,.2),24000)
                engine=self.engine();output=root/'temp_batch_0.wav';output.write_bytes(b'prior output')
                lock=threading.Lock();provider=SimpleNamespace(predict_compatible=lambda *args,**kwargs:(str(source),))
                copied=[]
                def fail_staging_open(fd,mode,*args,_recorded=copied,**kwargs):
                    handle=real_fdopen(fd,mode,*args,**kwargs)
                    if mode=='wb':
                        return _FailingStagingWriter(handle,_recorded)
                    return handle
                config={'A':{'voice':'Ryan','ref_audio':str(source),'ref_text':'Reference'}}
                with patch.object(engine,'_external_endpoint',return_value=(provider,lock)),patch.dict('sys.modules',{'gradio_client':SimpleNamespace(handle_file=lambda path:path)}),patch.object(tts.os,'fdopen',side_effect=fail_staging_open):
                    result=engine._external_batch([{'index':0,'speaker':'A','text':'known'}],config,str(root),kind)
                self.assertTrue(copied);self.assertEqual([],result['completed']);self.assertEqual([0],[i for i,_ in result['failed']])
                self.assertEqual(b'prior output',output.read_bytes())
                self.assertEqual([],list(root.glob('*.pending.*')))
                self.assertEqual([],list(root.glob('*.tmp')))
