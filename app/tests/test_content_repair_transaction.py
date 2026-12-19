"""Real content-repair HTTP requests are pinned to the whole preview under book admission and the script lock."""
from concurrent.futures import ThreadPoolExecutor
import contextlib
import hashlib
import json
from pathlib import Path
import tempfile
import threading
import unittest
from unittest.mock import patch
from fastapi import FastAPI
from fastapi.testclient import TestClient
from book_state_transaction import BOOK_STATE_BUSY_DETAIL
from routers import scripts_library

ROWS=[{'speaker':'NARRATOR','text':'Copyright Publisher','instruct':' Neutral. '},
      {'speaker':'NARRATOR','text':'The story began.','instruct':' Calm. '}]

STALE_DETAIL='Script changed after preview; preview it again.'
# Admission waits this long only inside the serialization test, so a slow
# fsync (btrfs) cannot turn the contended token check into a busy refusal.
# The 1.0 s production deadline (#2752) is left alone and has its own tests.
ADMISSION_WAIT=60

def direction(number):
    return {'entry_number':number,'expected_instruct':ROWS[number-1]['instruct'],
            'new_instruct':ROWS[number-1]['instruct'].strip()}

class ContentRepairTransactionTests(unittest.TestCase):
    def test_whole_script_token_rejects_changed_text_speaker_or_unselected_entry(self):
        app=FastAPI();app.include_router(scripts_library.router)
        with TestClient(app) as client:
            for change in ('text','speaker','unselected'):
                with self.subTest(change=change),tempfile.TemporaryDirectory() as tmp:
                    data_dir=Path(tmp)/'data';root=Path(tmp)/'scripts'
                    data_dir.mkdir();root.mkdir()
                    script=root/'book.json';script.write_text(json.dumps(ROWS))
                    with patch.object(scripts_library,'DATA_DIR',str(data_dir)), \
                         patch.object(scripts_library,'SCRIPTS_DIR',str(root)):
                        preview=client.get('/api/scripts/book/repair/content/preview').json()
                        updated=json.loads(json.dumps(ROWS))
                        if change=='unselected':updated[1]['text']='A newer story began.'
                        else:updated[0][change]='Changed after preview'
                        current=json.dumps(updated).encode();script.write_bytes(current)
                        response=client.post('/api/scripts/book/repair/content/apply',json={
                            'expected_sha256':preview['sha256'],'direction_changes':[direction(1)]})
                    self.assertEqual(409,response.status_code,response.text)
                    self.assertIn('Script changed after preview',response.text)
                    self.assertEqual(current,script.read_bytes())
                    self.assertEqual(['.active_book_transaction.json.lock','book.json','book.json.lock'],sorted(p.name for p in root.iterdir()))

    def test_two_real_http_workers_serialize_token_check_backup_and_publication(self):
        app=FastAPI();app.include_router(scripts_library.router)
        entered=threading.Event();release=threading.Event()
        second_at_admission=threading.Event();concurrent_apply=threading.Event()
        apply_calls=0;guard=threading.Lock();held=threading.local();snapshots=[]
        real_book_state=scripts_library.ensure_book_state
        real_saved_state=scripts_library.ensure_saved_book_state
        real_file_lock=scripts_library.file_lock
        real_snapshot=scripts_library.get_repair_script_snapshot
        real_apply=scripts_library.apply_content_selections
        def waiting(real,flag):
            @contextlib.contextmanager
            def admission(*args,**kwargs):
                if 'timeout' in kwargs:kwargs['timeout']=ADMISSION_WAIT
                if flag=='book' and entered.is_set() and not release.is_set():
                    # Handshake: the second request is about to wait on the
                    # admission lock that the paused first request holds.
                    second_at_admission.set()
                with real(*args,**kwargs) as value:
                    setattr(held,flag,True)
                    try:yield value
                    finally:setattr(held,flag,False)
            return admission
        @contextlib.contextmanager
        def script_lock(path,*args,**kwargs):
            with real_file_lock(path,*args,**kwargs) as value:
                held.script=path
                try:yield value
                finally:held.script=None
        def observed_snapshot(path):
            snapshots.append((getattr(held,'book',False),getattr(held,'saved',False),getattr(held,'script',None)==path))
            return real_snapshot(path)
        def paused_apply(entries,removals,directions):
            nonlocal apply_calls
            with guard:
                apply_calls+=1;n=apply_calls
            if n==1:
                entered.set()
                if not release.wait(5):raise RuntimeError('CPU fixture release timed out')
            else:
                concurrent_apply.set()
            return real_apply(entries,removals,directions)
        with tempfile.TemporaryDirectory() as tmp,TestClient(app) as first,TestClient(app) as second:
            data_dir=Path(tmp)/'data';root=Path(tmp)/'scripts'
            data_dir.mkdir();root.mkdir()
            script=root/'book.json';original=json.dumps(ROWS).encode();script.write_bytes(original)
            body={'expected_sha256':hashlib.sha256(original).hexdigest()}
            with patch.object(scripts_library,'DATA_DIR',str(data_dir)), \
                 patch.object(scripts_library,'SCRIPTS_DIR',str(root)), \
                 patch.object(scripts_library,'ensure_book_state',waiting(real_book_state,'book')), \
                 patch.object(scripts_library,'ensure_saved_book_state',waiting(real_saved_state,'saved')), \
                 patch.object(scripts_library,'file_lock',script_lock), \
                 patch.object(scripts_library,'get_repair_script_snapshot',observed_snapshot), \
                 patch.object(scripts_library,'apply_content_selections',side_effect=paused_apply),ThreadPoolExecutor(max_workers=2) as pool:
                a=pool.submit(first.post,'/api/scripts/book/repair/content/apply',json={**body,'direction_changes':[direction(1)]})
                b=None
                try:
                    self.assertTrue(entered.wait(5),'first request never entered repair')
                    b=pool.submit(second.post,'/api/scripts/book/repair/content/apply',json={**body,'direction_changes':[direction(2)]})
                    self.assertTrue(second_at_admission.wait(5),'second request never reached book admission')
                    self.assertFalse(concurrent_apply.wait(0.05),'second request entered repair while first held lock')
                    self.assertFalse(b.done(),'second request finished while the first held admission')
                finally:release.set()
                first_result=a.result(timeout=10);second_result=b.result(timeout=10)
                retry_result=second.post('/api/scripts/book/repair/content/apply',json={**body,'direction_changes':[direction(2)]})
            self.assertEqual(200,first_result.status_code,first_result.text)
            # Second waited at admission, then checked the token on the first
            # request's published bytes. The busy refusal would hide that check.
            self.assertEqual(409,second_result.status_code,second_result.text)
            self.assertEqual(STALE_DETAIL,second_result.json().get('detail'),second_result.text)
            self.assertNotEqual(BOOK_STATE_BUSY_DETAIL,second_result.json().get('detail'))
            self.assertEqual(409,retry_result.status_code,retry_result.text)
            self.assertEqual(STALE_DETAIL,retry_result.json().get('detail'),retry_result.text)
            self.assertEqual(1,apply_calls,'second request should never enter apply_content_selections')
            # Every token read happened under book admission, the saved-book
            # fence and the script's own lock: first, second and retry.
            self.assertEqual([(True,True,True)]*3,snapshots)
            self.assertEqual([{**ROWS[0],'instruct':'Neutral.'},ROWS[1]],json.loads(script.read_bytes()))
            self.assertEqual(original,(root/first_result.json()['backup']).read_bytes())
            self.assertEqual(sorted(['.active_book_transaction.json.lock','book.json','book.json.lock',first_result.json()['backup']]),sorted(p.name for p in root.iterdir()))

    def test_busy_book_admission_refuses_without_touching_the_script(self):
        app=FastAPI();app.include_router(scripts_library.router)
        with tempfile.TemporaryDirectory() as tmp,TestClient(app) as client:
            data_dir=Path(tmp)/'data';root=Path(tmp)/'scripts'
            data_dir.mkdir();root.mkdir()
            script=root/'book.json';original=json.dumps(ROWS).encode();script.write_bytes(original)
            body={'expected_sha256':hashlib.sha256(original).hexdigest(),'direction_changes':[direction(1)]}
            with patch.object(scripts_library,'DATA_DIR',str(data_dir)), \
                 patch.object(scripts_library,'SCRIPTS_DIR',str(root)), \
                 patch.object(scripts_library,'apply_content_selections') as apply:
                with scripts_library.ensure_book_state(str(data_dir)):
                    busy=client.post('/api/scripts/book/repair/content/apply',json=body)
                apply.assert_not_called()
            self.assertEqual(409,busy.status_code,busy.text)
            self.assertEqual(BOOK_STATE_BUSY_DETAIL,busy.json().get('detail'),busy.text)
            self.assertEqual(original,script.read_bytes())
            self.assertEqual(['book.json'],sorted(p.name for p in root.iterdir()))

    def test_brief_book_lock_release_under_one_second_succeeds(self):
        import time
        app=FastAPI();app.include_router(scripts_library.router)
        with tempfile.TemporaryDirectory() as tmp,TestClient(app) as client:
            data_dir=Path(tmp)/'data';root=Path(tmp)/'scripts'
            data_dir.mkdir();root.mkdir()
            script=root/'book.json';original=json.dumps(ROWS).encode();script.write_bytes(original)
            body={'expected_sha256':hashlib.sha256(original).hexdigest(),'direction_changes':[direction(1)]}
            acquired=threading.Event()
            def hold_briefly():
                with scripts_library.ensure_book_state(str(data_dir)):
                    acquired.set()
                    time.sleep(0.45)
            holder=threading.Thread(target=hold_briefly)
            holder.start()
            self.assertTrue(acquired.wait(5))
            try:
                with patch.object(scripts_library,'DATA_DIR',str(data_dir)), \
                     patch.object(scripts_library,'SCRIPTS_DIR',str(root)):
                    result=client.post('/api/scripts/book/repair/content/apply',json=body)
            finally:
                holder.join(5)
            self.assertEqual(200,result.status_code,result.text)
            self.assertEqual('repaired',result.json().get('status'))
            self.assertEqual([{**ROWS[0],'instruct':'Neutral.'},ROWS[1]],json.loads(script.read_bytes()))
