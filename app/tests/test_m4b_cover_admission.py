import asyncio
import heapq
import io
import json
from pathlib import Path
import signal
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
            with patch.object(editor, 'DATA_DIR', str(root)), TestClient(app) as client, \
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
            with patch.object(editor, 'DATA_DIR', str(root)), TestClient(app) as client:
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
            with patch.object(editor, 'DATA_DIR', str(root)), TestClient(app) as client:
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
            with patch.object(editor, 'DATA_DIR', str(root)), TestClient(app) as client:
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
            loop_id = None
            watchdog_lock = threading.Lock()
            watchdog = None
            watchdog_closed = False

            def arm_watchdog():
                nonlocal watchdog
                with watchdog_lock:
                    if watchdog is None and not watchdog_closed and not release.is_set():
                        timer = threading.Timer(5.0, release.set)
                        timer.daemon = True
                        timer.start()
                        watchdog = timer

            def stop_watchdog():
                nonlocal watchdog_closed
                release.set()
                with watchdog_lock:
                    watchdog_closed = True
                    timer = watchdog
                if timer is not None:
                    timer.cancel()

            def decode(image, *args, **kwargs):
                thread_id = threading.get_ident()
                threads.append(thread_id)
                if thread_id != loop_id and not release.is_set():
                    arm_watchdog()
                    arrived.set()
                    if not release.wait(10.0): raise TimeoutError('decode not released')
                else:
                    arrived.set()
                return original(image, *args, **kwargs)
            payload = image_bytes('JPEG')
            async def run():
                nonlocal loop_id
                loop_id = threading.get_ident()
                sample_interval = 0.02
                stop_heartbeat = threading.Event()
                heartbeat_started = threading.Event()
                heartbeat_error: list[BaseException] = []
                loop_cpu_clock = (
                    time.pthread_getcpuclockid(loop_id)
                    if hasattr(time, 'pthread_getcpuclockid') and hasattr(time, 'clock_gettime')
                    else None
                )
                sigcont_count = 0
                sigcont_installed = False
                prior_sigcont = None
                if hasattr(signal, 'SIGCONT') and threading.current_thread() is threading.main_thread():
                    prior_sigcont = signal.getsignal(signal.SIGCONT)
                    if prior_sigcont is not None:
                        def on_sigcont(signum, frame):
                            nonlocal sigcont_count
                            sigcont_count += 1
                            if callable(prior_sigcont):
                                prior_sigcont(signum, frame)

                        try:
                            signal.signal(signal.SIGCONT, on_sigcont)
                            sigcont_installed = True
                        except (OSError, ValueError):
                            sigcont_installed = False

                # Use a 1 ms beat when both POSIX SIGCONT observation and per-thread
                # CPU clocks are available. Without SIGCONT in a monitor window, keep
                # all unpaused wall time regardless of timer slack or wakeup latency.
                # When N SIGCONT signals fire, discount only the top N per-beat
                # non-CPU excesses so whole-process SIGSTOP intervals are excluded
                # without inflating active time or hiding unpaused stalls. Fall back
                # to 20 ms tick counting when SIGCONT is unavailable (for example
                # Windows or non-main-thread execution).
                tick_interval = (
                    0.001
                    if sigcont_installed and loop_cpu_clock is not None
                    else sample_interval
                )

                def read_loop_cpu():
                    if loop_cpu_clock is None:
                        return time.thread_time()
                    return time.clock_gettime(loop_cpu_clock)

                def read_sample_clocks():
                    while True:
                        sigcont_a = sigcont_count
                        wall_now = time.monotonic()
                        cpu_now = read_loop_cpu()
                        sigcont_b = sigcont_count
                        if sigcont_a == sigcont_b:
                            return wall_now, cpu_now, sigcont_b

                state_lock = threading.Lock()
                ticks = 0
                window_excesses: list[float] = []
                window_wall = time.monotonic()
                window_cpu = read_loop_cpu()

                def beat():
                    nonlocal ticks, window_wall, window_cpu
                    try:
                        if sigcont_installed and hasattr(signal, 'pthread_sigmask'):
                            try:
                                signal.pthread_sigmask(signal.SIG_BLOCK, {signal.SIGCONT})
                            except OSError:
                                pass
                        while not stop_heartbeat.wait(tick_interval):
                            with state_lock:
                                now_wall = time.monotonic()
                                d_wall = max(0.0, now_wall - window_wall)
                                window_wall = now_wall
                                if loop_cpu_clock is not None:
                                    now_cpu = time.clock_gettime(loop_cpu_clock)
                                    d_cpu = max(0.0, now_cpu - window_cpu)
                                    window_cpu = now_cpu
                                    excess = max(0.0, d_wall - d_cpu)
                                else:
                                    excess = d_wall
                                if sigcont_installed and excess > 0.0:
                                    window_excesses.append(excess)
                                ticks += 1
                                started = ticks == 1
                            if started:
                                heartbeat_started.set()
                    except BaseException as exc:
                        heartbeat_error.append(exc)
                        raise

                def wait_for_heartbeat():
                    deadline = time.monotonic() + 10.0
                    while not heartbeat_started.wait(sample_interval):
                        if heartbeat_error or not heartbeat.is_alive() or time.monotonic() >= deadline:
                            break

                def check_heartbeat():
                    if heartbeat_error:
                        raise heartbeat_error[0]
                    self.assertTrue(heartbeat.is_alive(), 'heartbeat exited unexpectedly')

                async def monitor_loop():
                    nonlocal window_wall, window_cpu
                    with state_lock:
                        ticks_before = ticks
                        window_excesses.clear()
                        wall_before, cpu_before, sigcont_before = read_sample_clocks()
                        window_wall = wall_before
                        window_cpu = cpu_before
                    while True:
                        try:
                            await asyncio.sleep(sample_interval)
                        except asyncio.CancelledError:
                            return
                        finally:
                            # Check the last interval even if the upload finishes before
                            # the next sample. Confirmed SIGSTOP/SIGCONT pauses are
                            # discounted by the top per-beat non-CPU excesses.
                            with state_lock:
                                wall_now, cpu_now, sigcont_now = read_sample_clocks()
                                wall_delta = max(0.0, wall_now - wall_before)
                                cpu_delta = max(0.0, cpu_now - cpu_before)
                                ticks_delta = ticks - ticks_before
                                sigcont_delta = sigcont_now - sigcont_before
                                tail_wall = max(0.0, wall_now - window_wall)
                                tail_cpu = max(0.0, cpu_now - window_cpu)
                                if sigcont_installed:
                                    if sigcont_delta <= 0:
                                        paused_est = 0.0
                                    else:
                                        excesses = list(window_excesses)
                                        tail_excess = (
                                            max(0.0, tail_wall - tail_cpu)
                                            if loop_cpu_clock is not None
                                            else tail_wall
                                        )
                                        if tail_excess > 0.0:
                                            excesses.append(tail_excess)
                                        if sigcont_delta >= len(excesses):
                                            paused_est = sum(excesses)
                                        else:
                                            paused_est = sum(heapq.nlargest(sigcont_delta, excesses))
                                        paused_est = min(paused_est, max(0.0, wall_delta - cpu_delta))
                                    active_delta = max(cpu_delta, wall_delta - paused_est)
                                    peer_delta = max(0.0, active_delta - cpu_delta)
                                else:
                                    peer_delta = ticks_delta * tick_interval
                                    active_delta = min(wall_delta, cpu_delta + peer_delta)
                                ticks_before = ticks
                                window_excesses.clear()
                                wall_before = wall_now
                                cpu_before = cpu_now
                                sigcont_before = sigcont_now
                                window_wall = wall_now
                                window_cpu = cpu_now
                            check_heartbeat()
                            self.assertLess(cpu_delta, 0.4, 'event loop stalled on CPU')
                            self.assertLess(peer_delta, 0.4, 'event loop stalled while heartbeat ran')
                            # Measure non-overlapping active time without double-counting
                            # concurrent loop CPU and peer heartbeat ticks.
                            self.assertLess(active_delta, 0.4, 'event loop stalled during upload')

                async def check_upload(client):
                    task = asyncio.create_task(client.post('/api/m4b_cover', files={'file': ('cover.jpg', payload, 'image/jpeg')}))
                    arrived_wait = asyncio.create_task(asyncio.to_thread(arrived.wait, 10.0))
                    try:
                        await asyncio.wait({task, arrived_wait}, return_when=asyncio.FIRST_COMPLETED)
                        self.assertTrue(arrived.is_set())
                        self.assertTrue(threads)
                        self.assertNotIn(loop_id, threads)
                        self.assertEqual(200, (await client.get('/ping')).status_code)
                        self.assertFalse(release.is_set())
                        self.assertFalse(task.done())
                        self.assertNotIn(loop_id, threads)
                    finally:
                        arrived.set()
                        stop_watchdog()
                        try:
                            await arrived_wait
                        finally:
                            response = await task
                    return response

                try:
                    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url='http://fixture') as client:
                        heartbeat = threading.Thread(target=beat, name='cover-heartbeat')
                        heartbeat.start()
                        try:
                            await asyncio.to_thread(wait_for_heartbeat)
                            check_heartbeat()
                            self.assertTrue(heartbeat_started.is_set(), 'heartbeat did not start')
                            monitor = asyncio.create_task(monitor_loop())
                            try:
                                await asyncio.sleep(0)  # Take the first sample before scheduling the upload.
                                response = await check_upload(client)
                            finally:
                                monitor.cancel()
                                await monitor
                        finally:
                            stop_heartbeat.set()
                            heartbeat.join(20.0)
                            if watchdog is not None:
                                watchdog.join(20.0)
                                self.assertFalse(watchdog.is_alive())
                            self.assertFalse(heartbeat.is_alive())
                            if heartbeat_error:
                                raise heartbeat_error[0]
                        self.assertNotIn(loop_id, threads)
                        self.assertEqual(200, response.status_code, response.text)
                finally:
                    if sigcont_installed:
                        signal.signal(signal.SIGCONT, prior_sigcont)
            with patch.object(editor, 'DATA_DIR', root), patch.object(Image.Image, 'load', side_effect=decode, autospec=True):
                asyncio.run(run())
