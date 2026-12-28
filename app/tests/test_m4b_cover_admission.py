import asyncio
import gc
import io
import json
from pathlib import Path
import subprocess
import tempfile
import threading
import time
import unittest
import warnings
from unittest.mock import patch

import httpx
from PIL import Image
from fastapi import FastAPI
from fastapi.testclient import TestClient
from routers import editor
from project import ProjectManager
from tests import test_chapter_export as fixtures
from tests.refactor_patch_helpers import get_editor_family, patch_family


# Allow three times the old 10 s budget for tool startup on loaded runners.
COVER_TOOL_TIMEOUT = 30


def get_cover_tool_timeout(started):
    """Allow one extra fixture encode at this runner's speed, up to the cover test cap."""
    return min(COVER_TOOL_TIMEOUT, 10 + time.monotonic() - started)


def image_bytes(fmt):
    data = io.BytesIO()
    Image.new('RGB', (32, 24), (30, 100, 170)).save(data, format=fmt)
    return data.getvalue()


class CoverToolTimeoutTests(unittest.TestCase):
    def test_budget_adds_the_measured_encode_up_to_the_cap(self):
        for elapsed, expected in ((0, 10), (11, 21), (100, COVER_TOOL_TIMEOUT)):
            with self.subTest(elapsed=elapsed), patch.object(time, 'monotonic', return_value=1000 + elapsed):
                self.assertEqual(expected, get_cover_tool_timeout(1000))


class M4bCoverAdmissionTests(unittest.TestCase):
    def test_finished_cover_probe_rejects_duplicate_nonfinite_and_wrong_typed_data(self):
        import media_process
        from m4b_cover import ensure_m4b_output_cover
        replies = [
            (b'{}',None),
            (b'{"streams":[],"streams":[]}',None),
            (b'{"streams":NaN}',None),
            (b'{"streams":{}}',None),
            (b'{"streams":[{"codec_type":"video","disposition":{"attached_pic":true}}]}','0'*64),
        ]
        with tempfile.TemporaryDirectory() as temporary:
            output = Path(temporary)/'private.m4b';output.write_bytes(b'bounded fixture')
            for reply,expected in replies:
                with self.subTest(reply=reply), patch.object(media_process,'run_owned_media_check',return_value=reply):
                    with self.assertRaises(ValueError):
                        ensure_m4b_output_cover(output,expected)

    def test_upload_pixel_limit_holds_when_pillow_warnings_are_ignored(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary); cover = root / 'm4b_cover.jpg'
            prior = image_bytes('JPEG'); cover.write_bytes(prior)
            app = FastAPI(); app.include_router(editor.router)
            with patch_family(get_editor_family(), 'DATA_DIR', str(root)), TestClient(app) as client, \
                    patch.object(Image, 'MAX_IMAGE_PIXELS', 400), warnings.catch_warnings():
                warnings.simplefilter('ignore', Image.DecompressionBombWarning)
                response = client.post('/api/m4b_cover', files={'file': ('cover.png', image_bytes('PNG'), 'image/png')})
                self.assertEqual(400, response.status_code, response.text)
                self.assertEqual(prior, cover.read_bytes())
                self.assertFalse(list(root.glob('m4b_cover.jpg.upload.*')))

    def test_invalid_and_truncated_uploads_preserve_prior_cover_and_remove_owned_stage(self):
        with tempfile.TemporaryDirectory() as root:
            root = Path(root); cover = root / 'm4b_cover.jpg'
            original = image_bytes('JPEG'); cover.write_bytes(original)
            foreign = root / 'm4b_cover.jpg.upload.foreign'; foreign.write_bytes(b'keep')
            app = FastAPI(); app.include_router(editor.router)
            with patch_family(get_editor_family(), 'DATA_DIR', str(root)), TestClient(app) as client:
                for data in (b'not an image', b'', image_bytes('JPEG')[:-60], image_bytes('PNG')[:-20]):
                    with self.subTest(length=len(data)):
                        response = client.post('/api/m4b_cover', files={'file': ('cover.jpg', data, 'image/jpeg')})
                        self.assertEqual(400, response.status_code, response.text)
                        self.assertEqual(original, cover.read_bytes())
                        self.assertEqual(b'keep', foreign.read_bytes())
                        self.assertEqual([foreign], list(root.glob('m4b_cover.jpg.upload.*')))

    def test_accepted_covers_survive_actual_m4b_mux_as_attached_picture(self):
        with tempfile.TemporaryDirectory() as root:
            root = Path(root); pm, chunks = fixtures._project(str(root)); pm.save_chunks(chunks)
            app = FastAPI(); app.include_router(editor.router)
            with patch_family(get_editor_family(), 'DATA_DIR', str(root)), TestClient(app) as client:
                for fmt in ('JPEG', 'PNG', 'GIF'):
                    with self.subTest(format=fmt):
                        payload = image_bytes(fmt)
                        response = client.post('/api/m4b_cover', files={'file': ('cover.' + fmt.lower(), payload, 'image/' + fmt.lower())})
                        self.assertEqual(200, response.status_code, response.text)
                        cover = root / 'm4b_cover.jpg'
                        if fmt == 'PNG': self.assertEqual(payload, cover.read_bytes())
                        with Image.open(cover) as image:
                            image.load(); self.assertEqual((32, 24), image.size)
                            self.assertEqual('PNG' if fmt == 'PNG' else 'JPEG', image.format)
                        ok, message = pm.merge_m4b(metadata={'cover_path': str(cover), 'title': 'Cover fixture'})
                        self.assertTrue(ok, message)
                        probe = subprocess.run(['ffprobe', '-v', 'error', '-show_streams', '-of', 'json', str(root / 'audiobook.m4b')],
                                               capture_output=True, text=True, check=True, timeout=COVER_TOOL_TIMEOUT)
                        streams = json.loads(probe.stdout)['streams']
                        pictures = [row for row in streams if row.get('disposition', {}).get('attached_pic')]
                        self.assertEqual(1, len(pictures))
                        self.assertEqual((32, 24), (pictures[0]['width'], pictures[0]['height']))
                        self.assertTrue(any(row['codec_type'] == 'audio' for row in streams))
                        self.assertFalse(list(root.glob('m4b_cover.jpg.upload.*')))

    def test_decoder_pixel_limits_and_publication_failure_preserve_prior_cover(self):
        with tempfile.TemporaryDirectory() as root:
            root = Path(root); cover = root / 'm4b_cover.jpg'
            original = image_bytes('JPEG'); cover.write_bytes(original)
            app = FastAPI(); app.include_router(editor.router)
            with patch_family(get_editor_family(), 'DATA_DIR', str(root)), TestClient(app) as client:
                for pixel_limit in (200, 400):
                    with self.subTest(pixel_limit=pixel_limit), patch.object(Image, 'MAX_IMAGE_PIXELS', pixel_limit):
                        response = client.post('/api/m4b_cover', files={'file': ('cover.png', image_bytes('PNG'), 'image/png')})
                        self.assertEqual(400, response.status_code, response.text)
                        self.assertEqual(original, cover.read_bytes())
                        self.assertFalse(list(root.glob('m4b_cover.jpg.upload.*')))
                with patch.object(editor.os, 'replace', side_effect=OSError('fixture cover publication failure')):
                    with self.assertRaisesRegex(OSError, 'fixture cover publication failure'):
                        client.post('/api/m4b_cover', files={'file': ('cover.gif', image_bytes('GIF'), 'image/gif')})
                self.assertEqual(original, cover.read_bytes())
                self.assertFalse(list(root.glob('m4b_cover.jpg.upload.*')))

    def test_missing_owned_stage_keeps_prior_cover_and_validation_status(self):
        with tempfile.TemporaryDirectory() as root:
            root = Path(root); cover = root / 'cover.jpg'
            original = image_bytes('PNG'); cover.write_bytes(original)
            with self.assertRaises(editor.HTTPException) as error:
                editor._apply_m4b_cover(str(root / 'missing.upload'), str(cover))
            self.assertEqual(400, error.exception.status_code)
            self.assertEqual(original, cover.read_bytes())
            self.assertEqual([cover], list(root.iterdir()))

    def test_validation_does_not_block_same_event_loop_http(self):
        with tempfile.TemporaryDirectory() as root:
            app = FastAPI(); app.include_router(editor.router)
            @app.get('/ping')
            async def ping(): return {'ok': True}
            arrived, release = threading.Event(), threading.Event()
            original = Image.Image.load
            threads = []
            def decode(image, *args, **kwargs):
                threads.append(threading.get_ident())
                arrived.set()
                self.assertTrue(release.wait(6), 'decode not released')
                self.assertTrue(release.is_set(), 'decode resumed before release')
                return original(image, *args, **kwargs)
            payload = image_bytes('JPEG')

            def loop_cpu_time():
                if hasattr(time, 'CLOCK_THREAD_CPUTIME_ID'):
                    return time.clock_gettime(time.CLOCK_THREAD_CPUTIME_ID)
                return time.thread_time()

            async def run():
                loop_id = threading.get_ident()
                async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url='http://fixture') as client:
                    # Count only work on this thread, so scheduling delays don't use the CPU budget.
                    started = loop_cpu_time()
                    task = asyncio.create_task(client.post('/api/m4b_cover', files={'file': ('cover.jpg', payload, 'image/jpeg')}))
                    watchdog = threading.Timer(5.0, release.set)
                    watchdog.start()
                    try:
                        self.assertTrue(await asyncio.to_thread(arrived.wait, 5.0))
                        self.assertEqual(200, (await client.get('/ping')).status_code)
                        self.assertFalse(release.is_set())
                        self.assertFalse(task.done())
                    finally:
                        release.set()
                        watchdog.cancel()
                        watchdog.join()
                        response = await task
                    cpu_delta = loop_cpu_time() - started
                    self.assertLess(cpu_delta, 0.4, 'cover upload blocked the event loop')
                    self.assertTrue(threads)
                    self.assertTrue(all(value != loop_id for value in threads))
                    self.assertEqual(200, response.status_code, response.text)
            # Late in a full test shard one full garbage collection can use most of the CPU budget.
            if gc.isenabled():
                self.addCleanup(gc.enable)
                gc.disable()
            with patch_family(get_editor_family(), 'DATA_DIR', root), patch.object(Image.Image, 'load', side_effect=decode, autospec=True):
                asyncio.run(run())

    def test_damaged_png_avif_and_eps_uploads_return_400_and_preserve_prior_cover(self):
        import shutil
        from tests.test_m4b_cover_bytes import DAMAGED_AVIF, DAMAGED_EPS, DAMAGED_PNG_CRC
        expected = 'Cover must contain a complete, decodable image'
        with tempfile.TemporaryDirectory() as root:
            root = Path(root); cover = root / 'm4b_cover.jpg'
            original = image_bytes('JPEG'); cover.write_bytes(original)
            app = FastAPI(); app.include_router(editor.router)
            with patch_family(get_editor_family(), 'DATA_DIR', str(root)), TestClient(app, raise_server_exceptions=False) as client:
                cases = [('png_bad_crc', 'cover.png', DAMAGED_PNG_CRC, 'image/png', None)]
                if DAMAGED_AVIF:
                    cases.append(('avif_real', 'cover.avif', DAMAGED_AVIF, 'image/avif', None))
                cases.append(('avif_runtime', 'cover.png', image_bytes('PNG'), 'image/png',
                              RuntimeError('Failed to decode image: Missing or empty image item')))
                if shutil.which('gs'):
                    cases.append(('eps_real', 'cover.eps', DAMAGED_EPS, 'image/x-eps', None))
                cases.append(('eps_called_process', 'cover.png', image_bytes('PNG'), 'image/png',
                              subprocess.CalledProcessError(1, ['gs'])))
                for label, fname, payload, ctype, exc in cases:
                    with self.subTest(case=label):
                        ctx = patch.object(Image.Image, 'load', side_effect=exc) if exc is not None else patch.object(Image, 'MAX_IMAGE_PIXELS', Image.MAX_IMAGE_PIXELS)
                        with ctx:
                            response = client.post('/api/m4b_cover', files={'file': (fname, payload, ctype)})
                        self.assertEqual(400, response.status_code, response.text)
                        self.assertEqual(expected, response.json()['detail'])
                        self.assertEqual(original, cover.read_bytes())
                        self.assertFalse(list(root.glob('m4b_cover.jpg.upload.*')))
