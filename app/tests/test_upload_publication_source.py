import asyncio
from contextlib import asynccontextmanager, nullcontext
import hashlib
import io
import json
from pathlib import Path
import random
import tempfile
import threading
import unittest
from unittest.mock import patch
import zipfile

from fastapi import FastAPI, UploadFile
import httpx
from routers import script
import ruijerd_upload_store
from tests.refactor_patch_helpers import patch_family
from tests.script_router_family import SCRIPT_ROUTER_FAMILY

TEXT = b'Shareable source paragraph.'


def epub(title='Fixture title', *, cover=None, metadata=True, text=TEXT):
    container = ('<container xmlns="urn:oasis:names:tc:opendocument:xmlns:container">'
                 '<rootfile full-path="book.opf"/></container>')
    meta = ('<metadata><dc:title>' + title + '</dc:title>'
            '<dc:creator>Fixture Author</dc:creator></metadata>') if metadata else ''
    cover_item = '<item id="cover" href="cover.png" media-type="image/png" properties="cover-image"/>' if cover else ''
    package = ('<package xmlns="http://www.idpf.org/2007/opf" xmlns:dc="http://purl.org/dc/elements/1.1/">'
               + meta + '<manifest><item id="body" href="body.xhtml" media-type="application/xhtml+xml"/>'
               + cover_item + '</manifest><spine><itemref idref="body"/></spine></package>')
    raw = io.BytesIO()
    with zipfile.ZipFile(raw, 'w') as archive:
        for name, data in [('META-INF/container.xml', container), ('book.opf', package),
                           ('body.xhtml', '<html><body><p>' + text.decode() + '</p></body></html>')]:
            # Equal fixture content must mean equal archive identity, including
            # when requests cross a ZIP timestamp's two-second boundary.
            archive.writestr(zipfile.ZipInfo(name), data)
        if cover:
            archive.writestr(zipfile.ZipInfo('cover.png'), cover)
    return raw.getvalue()


class UploadPublicationSourceTests(unittest.IsolatedAsyncioTestCase):
    async def test_epub_normalization_runs_off_event_loop(self):
        async with self.environment() as (_, _, client):
            loop_thread = threading.get_ident()
            worker_threads = []
            original = script._encode_epub_text
            def observed(text):
                worker_threads.append(threading.get_ident())
                return original(text)
            with patch_family(SCRIPT_ROUTER_FAMILY, '_encode_epub_text', side_effect=observed):
                response = await self.upload(client, epub())
            self.assertEqual(200, response.status_code, response.text)
            self.assertEqual(1, len(worker_threads))
            self.assertNotEqual(loop_thread, worker_threads[0])

    async def test_epub_storage_failure_is_not_reported_as_bad_input(self):
        async with self.environment() as (_, _, client):
            with patch_family(SCRIPT_ROUTER_FAMILY, 'extract_epub_text',
                              side_effect=OSError('controlled storage failure')):
                response = await self.upload(client, epub())
            self.assertEqual(503, response.status_code, response.text)

    async def test_epub_normalization_memory_failure_is_service_unavailable(self):
        async with self.environment() as (_, _, client):
            with patch_family(SCRIPT_ROUTER_FAMILY, '_encode_epub_text', side_effect=MemoryError()):
                response = await self.upload(client, epub())
            self.assertEqual(503, response.status_code, response.text)

    async def test_rollback_failure_does_not_mask_request_error(self):
        async with self.environment() as (_, _, client):
            self.assertEqual(200, (await self.upload(client, epub())).status_code)
            original = script.HTTPException(status_code=418, detail='controlled request failure')
            with patch_family(SCRIPT_ROUTER_FAMILY, 'apply_publication_source_update', side_effect=original), \
                    patch_family(SCRIPT_ROUTER_FAMILY, 'restore_publication_source_update',
                                 side_effect=ValueError('controlled rollback failure')):
                response = await self.upload(client, epub())
            self.assertEqual(418, response.status_code, response.text)
            self.assertEqual('controlled request failure', response.json()['detail'])

    async def test_epub_fallback_warning_redacts_credentials(self):
        async with self.environment() as (_, _, client):
            with patch_family(SCRIPT_ROUTER_FAMILY, 'get_epub_publication_candidate',
                              side_effect=ValueError('api_key=supersecret')):
                response = await self.upload(client, epub())
            self.assertEqual(200, response.status_code, response.text)
            warning = response.json()['publication_warnings'][0]
            self.assertNotIn('supersecret', warning)

    async def test_invalid_epub_publication_filename_is_a_controlled_refusal(self):
        async with self.environment() as (_, uploads, client):
            upload = UploadFile(filename='book\x1f.epub', file=io.BytesIO(epub()))
            try:
                with self.assertRaises(script.HTTPException) as caught:
                    await script.upload_file(upload, select_active=False)
            finally:
                await upload.close()
            self.assertEqual(400, caught.exception.status_code)
            self.assertIn('Invalid EPUB publication metadata', caught.exception.detail)
            self.assertEqual([], list(uploads.iterdir()))

    async def test_invalid_new_candidate_cannot_corrupt_existing_provenance(self):
        async with self.environment() as (_, uploads, client):
            self.assertEqual(200, (await self.upload(client, epub())).status_code)
            before = {path.name: path.read_bytes() for path in uploads.iterdir()}
            capture = script.get_epub_publication_candidate
            def malformed(*args, **options):
                result = capture(*args, **options)
                result['fields']['title'] = ['x' * 30000]
                return result
            with patch_family(SCRIPT_ROUTER_FAMILY, 'get_epub_publication_candidate', side_effect=malformed):
                response = await self.upload(client, epub('New origin'))
            self.assertEqual(409, response.status_code, response.text)
            self.assertEqual(before, {path.name: path.read_bytes() for path in uploads.iterdir()})

    @asynccontextmanager
    async def environment(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp); uploads = root / 'uploads'; uploads.mkdir()
            app = FastAPI(); app.include_router(script.router)
            import core
            with patch.object(core, 'DATA_DIR', str(root)), \
                    patch_family(SCRIPT_ROUTER_FAMILY, 'UPLOADS_DIR', str(uploads)), \
                    patch_family(SCRIPT_ROUTER_FAMILY, 'DATA_DIR', str(root)):
                async with httpx.AsyncClient(transport=httpx.ASGITransport(app, raise_app_exceptions=False),
                                             base_url='http://fixture') as client:
                    yield root, uploads, client

    async def upload(self, client, raw, name='book.epub', select=False):
        return await client.post('/api/upload', params={'select_active': str(select).lower()},
                                 files={'file': (name, raw, 'application/epub+zip')})

    async def test_capture_preserves_exact_origin_and_distinct_deduplicated_editions(self):
        # R5 original-bytes authority: identical bytes (renamed) are a
        # duplicate; a different EPUB with identical extracted text refuses
        # with 409 before any provenance/retained change, instead of adding
        # a second candidate whose bytes were never retained.
        async with self.environment() as (root, uploads, client):
            first = epub(); second = epub('Other edition')
            response = await self.upload(client, first, 'first.epub')
            self.assertEqual(200, response.status_code, response.text)
            self.assertEqual('available', response.json()['publication_status'])
            before = {p.name: p.read_bytes() for p in uploads.iterdir()}
            refused = await self.upload(client, second, 'second.epub')
            self.assertEqual(409, refused.status_code, refused.text)
            self.assertIn('retained', refused.json()['detail'].lower())
            self.assertEqual(before, {p.name: p.read_bytes() for p in uploads.iterdir()})
            response = await self.upload(client, first, 'repeat.epub')
            self.assertEqual(200, response.status_code, response.text)
            self.assertEqual('available', response.json()['publication_status'])
            source = uploads / 'first.txt'
            self.assertEqual(TEXT, source.read_bytes())
            record = json.loads(Path(str(source) + '.publication.json').read_bytes())
            self.assertEqual(hashlib.sha256(TEXT).hexdigest(), record['binding']['sha256'])
            self.assertEqual([hashlib.sha256(first).hexdigest()],
                             [row['origin']['sha256'] for row in record['candidates']])
            self.assertEqual([source, Path(str(source) + '.publication.json')],
                             [p for p in sorted(uploads.iterdir()) if not p.name.endswith('.source.epub')])
            # Read-aloud retention (#1779): the canonical retained EPUB holds
            # the first upload's exact bytes; the duplicate creates none.
            retained = uploads / 'first.source.epub'
            self.assertEqual(first, retained.read_bytes())
            self.assertEqual(['first.source.epub'],
                             [p.name for p in sorted(uploads.iterdir()) if p.name.endswith('.source.epub')])
            self.assertFalse((root / 'state.json').exists())

    async def test_origin_cap_refusal_preserves_prior_companion_and_source(self):
        # R5: the retained original locks the edition. The second distinct
        # origin (previously a second candidate until the four-origin cap)
        # now refuses with 409 before any change; the four-origin cap in
        # publication_source remains as a defence-in-depth limit.
        async with self.environment() as (_, uploads, client):
            response = await self.upload(client, epub('0'))
            self.assertEqual(200, response.status_code, response.text)
            before = {p.name: p.read_bytes() for p in uploads.iterdir()}
            response = await self.upload(client, epub('1'))
            self.assertEqual(409, response.status_code, response.text)
            self.assertEqual(before, {p.name: p.read_bytes() for p in uploads.iterdir()})
            response = await self.upload(client, epub('Fifth origin'))
            self.assertEqual(409, response.status_code, response.text)
            self.assertEqual(before, {p.name: p.read_bytes() for p in uploads.iterdir()})

    async def test_changed_capture_of_same_origin_requires_review_without_overwriting_it(self):
        async with self.environment() as (_, uploads, client):
            self.assertEqual(200, (await self.upload(client, epub())).status_code)
            companion = uploads / 'book.txt.publication.json'
            document = json.loads(companion.read_bytes())
            document['candidates'][0]['fields']['title'] = ['Edited prior capture']
            companion.write_text(json.dumps(document))
            before = {p.name: p.read_bytes() for p in uploads.iterdir()}
            response = await self.upload(client, epub())
            self.assertEqual(409, response.status_code, response.text)
            self.assertEqual(before, {p.name: p.read_bytes() for p in uploads.iterdir()})

    async def test_text_and_metadata_use_same_captured_bytes_even_if_stage_is_replaced(self):
        async with self.environment() as (_, uploads, client):
            original = epub(); replacement = epub('Replacement title', text=b'Replacement source words.')
            extract = script.extract_epub_text
            def replaced(path, **kwargs):
                # The parser receives a display label and captured bytes. A
                # different file at that label must never select its input.
                (uploads / path).write_bytes(replacement)
                return extract(path, **kwargs)
            with patch_family(SCRIPT_ROUTER_FAMILY, 'extract_epub_text', side_effect=replaced):
                response = await self.upload(client, original)
            self.assertEqual(200, response.status_code, response.text)
            self.assertEqual(TEXT, (uploads / 'book.txt').read_bytes())
            self.assertEqual(replacement, (uploads / 'book.epub').read_bytes())
            record = json.loads((uploads / 'book.txt.publication.json').read_bytes())
            self.assertEqual(hashlib.sha256(original).hexdigest(), record['candidates'][0]['origin']['sha256'])
            self.assertEqual(['Fixture title'], record['candidates'][0]['fields']['title'])

    async def test_deep_corrupt_companion_refuses_reimport_without_changing_existing_source(self):
        async with self.environment() as (_, uploads, client):
            self.assertEqual(200, (await self.upload(client, epub())).status_code)
            companion = uploads / 'book.txt.publication.json'
            companion.write_bytes(b'[' * 2000 + b']' * 2000)
            before = {p.name: p.read_bytes() for p in uploads.iterdir()}
            response = await self.upload(client, epub())
            self.assertEqual(409, response.status_code, response.text)
            self.assertEqual(before, {p.name: p.read_bytes() for p in uploads.iterdir()})

    async def test_missing_metadata_retains_readable_text_and_explicit_unavailable_origin(self):
        async with self.environment() as (_, uploads, client):
            response = await self.upload(client, epub(metadata=False))
            self.assertEqual(200, response.status_code, response.text)
            self.assertEqual('unavailable', response.json()['publication_status'])
            record = json.loads((uploads / 'book.txt.publication.json').read_bytes())
            self.assertEqual({'title': [], 'author': []}, record['candidates'][0]['fields'])
            self.assertTrue(record['candidates'][0]['warnings'])

    async def test_companion_staging_counts_against_actual_upload_quota(self):
        from PIL import Image
        image = io.BytesIO()
        with Image.frombytes('RGB', (64, 64), random.Random(17).randbytes(64 * 64 * 3)) as pixels:
            pixels.save(image, format='PNG')
        raw = epub(cover=image.getvalue())
        async with self.environment() as (_, uploads, client):
            existing = uploads / 'existing.txt'; existing.write_bytes(TEXT)
            with patch_family(SCRIPT_ROUTER_FAMILY, 'MAX_UPLOAD_STORAGE_BYTES', len(raw) + len(TEXT) * 2 + 10):
                response = await self.upload(client, raw)
            self.assertEqual(413, response.status_code, response.text)
            self.assertEqual([existing], list(uploads.iterdir()))
            self.assertEqual(TEXT, existing.read_bytes())

    async def test_failure_after_publication_and_failed_selection_retain_visible_provenance(self):
        # Reimport the identical archive: ZIP timestamps otherwise change its
        # origin digest when these two requests cross a two-second boundary.
        # R5: only identical bytes reach the provenance apply; a different
        # edition refuses before apply, so this test uses the same bytes.
        raw = epub()
        async with self.environment() as (_, uploads, client):
            self.assertEqual(200, (await self.upload(client, raw, 'book.epub')).status_code)
            before = {p.name: p.read_bytes() for p in uploads.iterdir()}
            visible = {}
            apply = script.apply_publication_source_update
            def fail_after_replace(update):
                apply(update)
                visible.update({p.name: p.read_bytes() for p in uploads.iterdir()})
                raise OSError('fixture after publication')
            with patch_family(SCRIPT_ROUTER_FAMILY, 'apply_publication_source_update', side_effect=fail_after_replace):
                self.assertEqual(500, (await self.upload(client, raw, 'book.epub')).status_code)
            self.assertEqual(visible, {p.name: p.read_bytes() for p in uploads.iterdir()})
            with patch.object(ruijerd_upload_store, 'ensure_book_switch_allowed', return_value=nullcontext()), \
                 patch.object(ruijerd_upload_store, 'apply_book_input_selection', side_effect=ValueError('fixture selection refusal')):
                response = await self.upload(client, raw, 'book.epub', select=True)
                self.assertEqual(409, response.status_code, response.text)
                self.assertNotIn('fixture selection refusal', response.text)
            self.assertEqual(visible, {p.name: p.read_bytes() for p in uploads.iterdir()})

            self.assertEqual(before['book.txt'], visible['book.txt'])
            previous = json.loads(before['book.txt.publication.json'])
            current = json.loads(visible['book.txt.publication.json'])
            self.assertEqual(previous['candidates'], current['candidates'])
            self.assertEqual(1, len(current['candidates']))

    async def test_cancelled_publication_waits_then_preserves_foreign_selected_provenance(self):
        async with self.environment() as (root, uploads, client):
            raw = epub()
            self.assertEqual(200, (await self.upload(client, raw, 'book.epub')).status_code)
            before = {p.name: p.read_bytes() for p in uploads.iterdir()}
            entered, release = threading.Event(), threading.Event()
            apply = script.apply_publication_source_update
            def paused(update):
                apply(update); entered.set()
                if not release.wait(3):
                    raise TimeoutError('fixture publication worker not released')
            upload = UploadFile(filename='cancelled.epub', file=io.BytesIO(raw))
            with patch_family(SCRIPT_ROUTER_FAMILY, 'apply_publication_source_update', side_effect=paused):
                task = asyncio.create_task(script.upload_file(upload, select_active=False))
                try:
                    self.assertTrue(await asyncio.to_thread(entered.wait, 2))
                    visible = {p.name: p.read_bytes() for p in uploads.iterdir()}
                    selected = await client.post('/api/uploads/select', json={'filename': 'book.txt'})
                    self.assertEqual(200, selected.status_code, selected.text)
                    task.cancel(); await asyncio.sleep(.02)
                    self.assertFalse(task.done())
                finally:
                    release.set()
                with self.assertRaises(asyncio.CancelledError):
                    await asyncio.wait_for(task, 3)
            await upload.close()
            self.assertEqual(visible, {p.name: p.read_bytes() for p in uploads.iterdir()})
            self.assertEqual(before['book.txt'], visible['book.txt'])
            self.assertEqual(1, len(json.loads(visible['book.txt.publication.json'])['candidates']))
            self.assertEqual(str(uploads / 'book.txt'), json.loads((root / 'state.json').read_bytes())['input_file_path'])

    async def test_failure_before_duplicate_provenance_write_preserves_prior_bytes(self):
        async with self.environment() as (_, uploads, client):
            raw = epub()
            self.assertEqual(200, (await self.upload(client, raw, 'book.epub')).status_code)
            before = {p.name: p.read_bytes() for p in uploads.iterdir()}
            with patch_family(SCRIPT_ROUTER_FAMILY, 'apply_publication_source_update', side_effect=OSError('before write')):
                response = await self.upload(client, raw, 'book.epub')
            self.assertEqual(500, response.status_code)
            self.assertEqual(before, {p.name: p.read_bytes() for p in uploads.iterdir()})

    async def test_epub_with_damaged_png_avif_or_eps_cover_imports_without_cover(self):
        import subprocess
        from PIL import Image
        from tests.test_m4b_cover_bytes import DAMAGED_PNG_CRC
        valid_png = io.BytesIO()
        with Image.new('RGB', (8, 6), (30, 100, 170)) as image:
            image.save(valid_png, format='PNG')
        cases = [
            ('png_bad_crc', epub(cover=DAMAGED_PNG_CRC), None),
            ('avif_runtime_error', epub(cover=valid_png.getvalue()),
             RuntimeError('Failed to decode image: Missing or empty image item')),
            ('eps_called_process_error', epub(cover=valid_png.getvalue()),
             subprocess.CalledProcessError(1, ['gs'])),
        ]
        for label, archive, exc in cases:
            with self.subTest(case=label):
                async with self.environment() as (_, uploads, client):
                    ctx = patch.object(Image.Image, 'load', side_effect=exc) if exc is not None else nullcontext()
                    with ctx:
                        response = await self.upload(client, archive, f'{label}.epub')
                    self.assertEqual(200, response.status_code, response.text)
                    payload = response.json()
                    self.assertEqual('available', payload['publication_status'])
                    source = uploads / f'{label}.txt'
                    self.assertEqual(TEXT, source.read_bytes())
                    record = json.loads(Path(str(source) + '.publication.json').read_bytes())
                    candidate = record['candidates'][0]
                    self.assertEqual('unavailable', candidate['cover_status'])
                    self.assertIsNone(candidate['cover'])
                    self.assertTrue(any('Cover must contain a complete, decodable image' in w
                                        for w in candidate['warnings']), candidate['warnings'])
