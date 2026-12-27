"""Native storage limits include simultaneous uploads and EPUB expansion."""
import asyncio
from contextlib import contextmanager
import io
from pathlib import Path
import tempfile
import threading
import unittest
from unittest.mock import patch

from fastapi import FastAPI, HTTPException, UploadFile
import httpx
from routers import script
from tests.test_support import HANG_SECONDS
from tests.refactor_patch_helpers import patch_family
from tests.script_router_family import SCRIPT_ROUTER_FAMILY


class ScriptUploadQuotaTests(unittest.IsolatedAsyncioTestCase):
    async def test_oversized_upload_cleanup_leaves_other_requests_responsive(self):
        from source_upload_stage import OwnedSourceUploadStage
        with tempfile.TemporaryDirectory() as tmp:
            uploads = Path(tmp) / 'uploads'
            uploads.mkdir()
            entered, release = threading.Event(), threading.Event()
            original, loop_thread = OwnedSourceUploadStage.close, threading.get_ident()
            worker_threads = []
            def paused_close(stage):
                if stage._stream is not None and not entered.is_set():
                    worker_threads.append(threading.get_ident())
                    entered.set()
                    if not release.wait(4):
                        raise TimeoutError('failure cleanup worker was not released')
                return original(stage)
            with patch('core.DATA_DIR', tmp), patch_family(SCRIPT_ROUTER_FAMILY, 'UPLOADS_DIR', str(uploads)), patch_family(SCRIPT_ROUTER_FAMILY, 'DATA_DIR', tmp), \
                 patch_family(SCRIPT_ROUTER_FAMILY, 'MAX_SCRIPT_UPLOAD_BYTES', 4), \
                 patch.object(OwnedSourceUploadStage, 'close', paused_close):
                async with httpx.AsyncClient(transport=httpx.ASGITransport(app=self.app()), base_url='http://fixture') as client:
                    task = asyncio.create_task(client.post('/api/upload', files={'file': ('book.txt', b'12345')}))
                    try:
                        self.assertTrue(await asyncio.to_thread(entered.wait, 3))
                        self.assertNotEqual(loop_thread, worker_threads[0])
                        self.assertFalse(task.done())
                        self.assertEqual({'ok': True}, (await client.get('/fixture/ping')).json())
                    finally:
                        release.set()
                        response = await asyncio.wait_for(task, 3)
                    self.assertEqual(413, response.status_code, response.text)
            self.assertEqual([], list(uploads.iterdir()))
            with script.file_lock(str(uploads) + '.quota', timeout=.1):
                pass

    async def test_exhausted_filename_collisions_refuse_without_changing_retained_files(self):
        with tempfile.TemporaryDirectory() as tmp:
            uploads = Path(tmp) / 'uploads'
            uploads.mkdir()
            names = ['book.txt'] + [f'book_{number}.txt' for number in range(2, 1002)]
            retained = {name + '.publication.json': b'retained evidence' for name in names}
            for name, data in retained.items():
                (uploads / name).write_bytes(data)
            with patch('core.DATA_DIR', tmp), patch_family(SCRIPT_ROUTER_FAMILY, 'UPLOADS_DIR', str(uploads)), patch_family(SCRIPT_ROUTER_FAMILY, 'DATA_DIR', tmp):
                async with httpx.AsyncClient(transport=httpx.ASGITransport(app=self.app()), base_url='http://fixture') as client:
                    response = await client.post('/api/upload', files={'file': ('book.txt', b'new source')})
                self.assertEqual(409, response.status_code, response.text)
                self.assertIn('filename collisions', response.json()['detail'])
            self.assertEqual(retained, {path.name: path.read_bytes() for path in uploads.iterdir()})

    async def test_cleanup_failure_preserves_original_upload_refusal(self):
        from source_upload_stage import OwnedSourceUploadStage
        for status in (413, 409):
            with self.subTest(status=status), tempfile.TemporaryDirectory() as tmp:
                uploads = Path(tmp) / 'uploads'
                uploads.mkdir()
                close = OwnedSourceUploadStage.close
                def close_then_fail(stage):
                    close(stage)
                    raise OSError('controlled secondary cleanup error')
                async def refuse(file, stage, limit):
                    stage.write(b'part')
                    raise HTTPException(status_code=409, detail='controlled provenance refusal')
                with patch_family(SCRIPT_ROUTER_FAMILY, 'UPLOADS_DIR', str(uploads)), \
                     patch_family(SCRIPT_ROUTER_FAMILY, 'DATA_DIR', tmp), \
                     patch_family(SCRIPT_ROUTER_FAMILY, 'MAX_SCRIPT_UPLOAD_BYTES', 4), \
                     patch.object(OwnedSourceUploadStage, 'close', close_then_fail), \
                     self.assertLogs('AlexandriaUI', level='WARNING'):
                    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=self.app()), base_url='http://fixture') as client:
                        if status == 409:
                            with patch_family(SCRIPT_ROUTER_FAMILY, '_save_upload_limited', side_effect=refuse):
                                response = await client.post('/api/upload', files={'file': ('book.txt', b'12345')})
                        else:
                            response = await client.post('/api/upload', files={'file': ('book.txt', b'12345')})
                    self.assertEqual(status, response.status_code, response.text)
                    self.assertEqual('Uploaded file is too large.' if status == 413 else
                                     'controlled provenance refusal', response.json()['detail'])
                self.assertEqual([], list(uploads.iterdir()))
                with script.file_lock(str(uploads) + '.quota', timeout=.1):
                    pass

    def app(self):
        app = FastAPI()
        app.include_router(script.router)
        @app.get('/fixture/ping')
        async def ping():
            return {'ok': True}
        return app

    async def test_unsupported_extensions_store_no_files(self):
        with tempfile.TemporaryDirectory() as tmp:
            uploads = Path(tmp) / 'uploads'
            uploads.mkdir()
            with patch('core.DATA_DIR', tmp), patch_family(SCRIPT_ROUTER_FAMILY, 'UPLOADS_DIR', str(uploads)), patch_family(SCRIPT_ROUTER_FAMILY, 'DATA_DIR', tmp):
                async with httpx.AsyncClient(transport=httpx.ASGITransport(app=self.app()), base_url='http://fixture') as client:
                    for filename in ('payload.bin', 'payload.exe', 'unsupported.pdf'):
                        with self.subTest(filename=filename):
                            result = await client.post('/api/upload', files={'file': (filename, b'not a source document')})
                            self.assertEqual(400, result.status_code, result.text)
                            self.assertEqual([], list(uploads.iterdir()))

    async def test_parallel_admissions_cannot_both_consume_the_same_free_bytes(self):
        with tempfile.TemporaryDirectory() as tmp:
            uploads = Path(tmp) / 'uploads'
            uploads.mkdir()
            entered, release = threading.Event(), threading.Event()
            original = script._save_upload_limited
            saves = []
            async def paused_save(file, path, limit):
                saves.append(path)
                if len(saves) == 1:
                    entered.set()
                    while not release.is_set():
                        await asyncio.sleep(.005)
                return await original(file, path, limit)
            with patch('core.DATA_DIR', tmp), patch_family(SCRIPT_ROUTER_FAMILY, 'UPLOADS_DIR', str(uploads)), patch_family(SCRIPT_ROUTER_FAMILY, 'DATA_DIR', tmp), \
                 patch_family(SCRIPT_ROUTER_FAMILY, 'MAX_UPLOAD_STORAGE_BYTES', 10, create=True), \
                 patch_family(SCRIPT_ROUTER_FAMILY, '_save_upload_limited', side_effect=paused_save):
                async with httpx.AsyncClient(transport=httpx.ASGITransport(app=self.app()), base_url='http://fixture') as client:
                    first = asyncio.create_task(client.post('/api/upload', files={'file': ('one.txt', b'123456')}))
                    second = None
                    try:
                        self.assertTrue(await asyncio.to_thread(entered.wait, 2))
                        second = asyncio.create_task(client.post('/api/upload', files={'file': ('two.md', b'abcdef')}))
                        await asyncio.sleep(.03)
                        self.assertEqual({'ok': True}, (await client.get('/fixture/ping')).json())
                        release.set()
                        results = await asyncio.gather(first, second)
                        self.assertEqual([200, 413], sorted(result.status_code for result in results))
                        files = list(uploads.iterdir())
                        self.assertEqual(1, len(files))
                        self.assertEqual(6, sum(path.stat().st_size for path in files))
                    finally:
                        release.set()
                        await asyncio.gather(*[task for task in (first, second) if task is not None], return_exceptions=True)

    async def test_epub_expansion_refusal_removes_only_its_new_files(self):
        with tempfile.TemporaryDirectory() as tmp:
            uploads = Path(tmp) / 'uploads'
            uploads.mkdir()
            existing = uploads / 'existing.txt'
            existing.write_bytes(b'old source')
            with patch('core.DATA_DIR', tmp), patch_family(SCRIPT_ROUTER_FAMILY, 'UPLOADS_DIR', str(uploads)), patch_family(SCRIPT_ROUTER_FAMILY, 'DATA_DIR', tmp), \
                 patch_family(SCRIPT_ROUTER_FAMILY, 'MAX_UPLOAD_STORAGE_BYTES', 32, create=True), \
                 patch_family(SCRIPT_ROUTER_FAMILY, 'extract_epub_text', return_value=('あ' * 20, None, False)):
                async with httpx.AsyncClient(transport=httpx.ASGITransport(app=self.app()), base_url='http://fixture') as client:
                    response = await client.post('/api/upload', files={'file': ('book.EPUB', b'fixture archive')})
                    self.assertEqual(413, response.status_code, response.text)
                    self.assertEqual([existing], list(uploads.iterdir()))
                    self.assertEqual(b'old source', existing.read_bytes())
                    self.assertFalse((Path(tmp) / 'state.json').exists())

    async def test_cancelled_waiter_settles_lock_admission_and_releases_it(self):
        with tempfile.TemporaryDirectory() as tmp:
            uploads = Path(tmp) / 'uploads'
            uploads.mkdir()
            source = UploadFile(filename='cancelled.txt', file=io.BytesIO(b'cancelled content'))
            lease = script.file_lock(str(uploads) + '.quota')
            lease.__enter__()
            task = None
            waiting, native_lock = threading.Event(), script.file_lock
            @contextmanager
            def observed_lock(*args, **kwargs):
                waiting.set()
                with native_lock(*args, **kwargs):
                    yield
            with patch('core.DATA_DIR', tmp), patch_family(SCRIPT_ROUTER_FAMILY, 'UPLOADS_DIR', str(uploads)), patch_family(SCRIPT_ROUTER_FAMILY, 'DATA_DIR', tmp), \
                    patch_family(SCRIPT_ROUTER_FAMILY, 'file_lock', observed_lock):
                try:
                    task = asyncio.create_task(script.upload_file(source))
                    self.assertTrue(await asyncio.to_thread(waiting.wait, HANG_SECONDS), 'the upload never waited for the quota lock')
                    task.cancel()
                    await asyncio.sleep(.01)
                    task.cancel()
                    await asyncio.sleep(.01)
                    self.assertFalse(task.done(), 'cancelled admission abandoned its live lock worker')
                finally:
                    lease.__exit__(None, None, None)
                with self.assertRaises(asyncio.CancelledError):
                    await asyncio.wait_for(task, HANG_SECONDS)
                with script.file_lock(str(uploads) + '.quota', timeout=.1):
                    pass
                self.assertEqual([], list(uploads.iterdir()))
                self.assertFalse((Path(tmp) / 'state.json').exists())
                await source.close()

    async def test_cancelled_path_claim_finishes_then_removes_its_owned_file(self):
        with tempfile.TemporaryDirectory() as tmp:
            uploads = Path(tmp) / 'uploads'
            uploads.mkdir()
            source = UploadFile(filename='cancelled.txt', file=io.BytesIO(b'cancelled content'))
            entered, release = threading.Event(), threading.Event()
            original = script.create_source_upload_stage
            def paused_claim(directory, **options):
                path = original(directory, **options)
                entered.set()
                if not release.wait(2):
                    raise AssertionError('path-claim fixture was not released')
                return path
            with patch('core.DATA_DIR', tmp), patch_family(SCRIPT_ROUTER_FAMILY, 'UPLOADS_DIR', str(uploads)), patch_family(SCRIPT_ROUTER_FAMILY, 'DATA_DIR', tmp), \
                 patch_family(SCRIPT_ROUTER_FAMILY, 'create_source_upload_stage', side_effect=paused_claim):
                task = asyncio.create_task(script.upload_file(source))
                try:
                    self.assertTrue(await asyncio.to_thread(entered.wait, 2))
                    task.cancel()
                    await asyncio.sleep(.02)
                    self.assertFalse(task.done())
                finally:
                    release.set()
                with self.assertRaises(asyncio.CancelledError):
                    await asyncio.wait_for(task, HANG_SECONDS)
                self.assertEqual([], list(uploads.iterdir()))
                self.assertFalse((Path(tmp) / 'state.json').exists())
                with script.file_lock(str(uploads) + '.quota', timeout=.1):
                    pass
                await source.close()

    async def test_exact_aggregate_boundary_and_existing_individual_limit(self):
        with tempfile.TemporaryDirectory() as tmp:
            uploads = Path(tmp) / 'uploads'
            uploads.mkdir()
            (uploads / 'old.txt').write_bytes(b'old!')
            with patch('core.DATA_DIR', tmp), patch_family(SCRIPT_ROUTER_FAMILY, 'UPLOADS_DIR', str(uploads)), patch_family(SCRIPT_ROUTER_FAMILY, 'DATA_DIR', tmp), \
                 patch_family(SCRIPT_ROUTER_FAMILY, 'MAX_UPLOAD_STORAGE_BYTES', 10):
                async with httpx.AsyncClient(transport=httpx.ASGITransport(app=self.app()), base_url='http://fixture') as client:
                    response = await client.post('/api/upload', files={'file': ('new.MD', b'123456')})
                    self.assertEqual(200, response.status_code, response.text)
                    from book_state_transaction import get_book_operation_token
                    self.assertEqual(get_book_operation_token(tmp), response.json()['book_identity_token'])
                    self.assertEqual(10, sum(path.stat().st_size for path in uploads.iterdir()))
                    response = await client.post('/api/upload', files={'file': ('one_more.txt', b'x')})
                    self.assertEqual(413, response.status_code)
                    self.assertFalse((uploads / 'one_more.txt').exists())
            with patch('core.DATA_DIR', tmp), patch_family(SCRIPT_ROUTER_FAMILY, 'UPLOADS_DIR', str(uploads)), patch_family(SCRIPT_ROUTER_FAMILY, 'DATA_DIR', tmp), \
                 patch_family(SCRIPT_ROUTER_FAMILY, 'MAX_UPLOAD_STORAGE_BYTES', 100), \
                 patch_family(SCRIPT_ROUTER_FAMILY, 'MAX_SCRIPT_UPLOAD_BYTES', 4):
                async with httpx.AsyncClient(transport=httpx.ASGITransport(app=self.app()), base_url='http://fixture') as client:
                    response = await client.post('/api/upload', files={'file': ('oversized.txt', b'12345')})
                    self.assertEqual(413, response.status_code)
                    self.assertFalse((uploads / 'oversized.txt').exists())
                    self.assertEqual(b'old!', (uploads / 'old.txt').read_bytes())

    async def test_busy_storage_returns_retryable_status_then_admits_after_release(self):
        with tempfile.TemporaryDirectory() as tmp:
            uploads = Path(tmp) / 'uploads'
            uploads.mkdir()
            original = script.file_lock
            held = original(str(uploads) + '.quota')
            held.__enter__()
            def short_lock(path):
                return original(path, timeout=.02)
            with patch('core.DATA_DIR', tmp), patch_family(SCRIPT_ROUTER_FAMILY, 'UPLOADS_DIR', str(uploads)), patch_family(SCRIPT_ROUTER_FAMILY, 'DATA_DIR', tmp), \
                 patch_family(SCRIPT_ROUTER_FAMILY, 'file_lock', side_effect=short_lock):
                async with httpx.AsyncClient(transport=httpx.ASGITransport(app=self.app()), base_url='http://fixture') as client:
                    try:
                        response = await client.post('/api/upload', files={'file': ('book.txt', b'content')})
                        self.assertEqual(503, response.status_code, response.text)
                        self.assertIn('retry', response.json()['detail'])
                        self.assertEqual([], list(uploads.iterdir()))
                    finally:
                        held.__exit__(None, None, None)
                    response = await client.post('/api/upload', files={'file': ('book.txt', b'content')})
                    self.assertEqual(200, response.status_code, response.text)
                    self.assertEqual(b'content', (uploads / 'book.txt').read_bytes())
