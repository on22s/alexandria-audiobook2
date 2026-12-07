"""Real content-repair HTTP requests are pinned to the whole preview under one file lock."""
from concurrent.futures import ThreadPoolExecutor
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

BUSY_CONFLICT_DETAILS = {
    'Script is busy; preview it again.',
    BOOK_STATE_BUSY_DETAIL,
}
SERIALIZED_CONFLICT_DETAILS = {
    'Script changed after preview; preview it again.',
    *BUSY_CONFLICT_DETAILS,
}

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
        entered=threading.Event();second_entered_route=threading.Event()
        concurrent_apply=threading.Event();release=threading.Event()
        route_calls=0;apply_calls=0;guard=threading.Lock()
        real_route=scripts_library._apply_content_repair_sync
        real_apply=scripts_library.apply_content_selections
        def observed_route(*args,**kwargs):
            nonlocal route_calls
            with guard:
                route_calls+=1;n=route_calls
            if n==2:second_entered_route.set()
            return real_route(*args,**kwargs)
        def paused_apply(entries,removals,directions):
            nonlocal apply_calls
            with guard:
                apply_calls+=1;n=apply_calls
            if n==1:
                entered.set()
                if not release.wait(3):raise RuntimeError('CPU fixture release timed out')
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
                 patch.object(scripts_library,'_apply_content_repair_sync',side_effect=observed_route), \
                 patch.object(scripts_library,'apply_content_selections',side_effect=paused_apply),ThreadPoolExecutor(max_workers=2) as pool:
                a=pool.submit(first.post,'/api/scripts/book/repair/content/apply',json={**body,'direction_changes':[direction(1)]})
                finished_while_held=False
                try:
                    self.assertTrue(entered.wait(2),'first request never entered repair')
                    b=pool.submit(second.post,'/api/scripts/book/repair/content/apply',json={**body,'direction_changes':[direction(2)]})
                    self.assertTrue(second_entered_route.wait(2),'second request worker never entered repair route')
                    self.assertFalse(concurrent_apply.wait(0.05),'second request entered repair while first held lock')
                    finished_while_held=b.done()
                finally:release.set()
                first_result=a.result(timeout=4);second_result=b.result(timeout=4)
                retry_result=second.post('/api/scripts/book/repair/content/apply',json={**body,'direction_changes':[direction(2)]})
            self.assertEqual(200,first_result.status_code,first_result.text)
            self.assertEqual(409,second_result.status_code,second_result.text)
            expected_details=BUSY_CONFLICT_DETAILS if finished_while_held else SERIALIZED_CONFLICT_DETAILS
            self.assertIn(second_result.json().get('detail'),expected_details,second_result.text)
            self.assertEqual(409,retry_result.status_code,retry_result.text)
            self.assertIn('Script changed after preview',retry_result.text)
            self.assertEqual(1,apply_calls,'second request should never enter apply_content_selections')
            self.assertEqual([{**ROWS[0],'instruct':'Neutral.'},ROWS[1]],json.loads(script.read_bytes()))
            self.assertEqual(original,(root/first_result.json()['backup']).read_bytes())
            self.assertEqual(sorted(['.active_book_transaction.json.lock','book.json','book.json.lock',first_result.json()['backup']]),sorted(p.name for p in root.iterdir()))
