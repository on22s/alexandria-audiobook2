from collections import deque
import contextlib
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import threading
import time
from types import SimpleNamespace
import unittest
from unittest.mock import DEFAULT, patch

import numpy as np
import soundfile as sf
import alexandria_preparer_rocm_compatible as preparer
import zanoba_preparer_runtime
import zanoba_preparer_transcription

ROOT = Path(__file__).resolve().parents[2]


class _SimulatedClock:
    """Deterministic clock and Event/Thread stand-ins for silence-watchdog tests."""

    def __init__(self):
        self.now = 0.0
        self.wakes_at = None
        self.watching = False
        self.changed = changed = threading.Condition()
        clock = self

        class Event:
            def __init__(self):
                self.flag = False

            def is_set(self):
                return self.flag

            def set(self):
                with changed:
                    self.flag = True
                    changed.notify_all()

            def wait(self, timeout=None):
                with changed:
                    if self.flag:
                        return True
                    clock.wakes_at = wakes_at = clock.now + (timeout or 0.0)
                    changed.notify_all()
                    changed.wait_for(lambda: self.flag or clock.now >= wakes_at)
                    clock.wakes_at = None
                    return self.flag

        class Thread(threading.Thread):
            def __init__(self, *args, **kwargs):
                super().__init__(*args, **kwargs)
                self._is_watchdog = getattr(kwargs.get("target"), "__name__", "") == "_watchdog"

            def start(self):
                if self._is_watchdog:
                    with changed:
                        clock.watching = True
                        changed.notify_all()
                super().start()

            def run(self):
                try:
                    super().run()
                finally:
                    if self._is_watchdog:
                        with changed:
                            clock.watching = False
                            changed.notify_all()

        self.threading = SimpleNamespace(Event=Event, Thread=Thread, Lock=threading.Lock)
        self.time = SimpleNamespace(monotonic=lambda: self.now, sleep=lambda _s: None)

    def _wait_for_watchdog(self):
        self.changed.wait_for(
            lambda: not self.watching or (self.wakes_at is not None and self.wakes_at > self.now)
        )

    def advance(self, seconds):
        end = self.now + seconds
        with self.changed:
            self._wait_for_watchdog()
            while self.watching and self.now < end:
                self.now = min(end, self.wakes_at)
                self.changed.notify_all()
                self._wait_for_watchdog()
            if self.watching:
                self.now = max(self.now, end)


class _ScriptedWhisperProcess:
    """Fake owned whisper.cpp process whose stdout stream drives a simulated clock."""

    def __init__(self, clock, steps, output_path, *, write_output=True, stderr_text="", returncode=0):
        self.clock = clock
        self.output_path = Path(output_path)
        self.write_output = write_output
        self.final_rc = returncode
        self.returncode = None
        self.stopped_at = None
        self.pid = 99999998

        proc = self

        class _OutStream(io.RawIOBase):
            def __init__(self):
                self._steps = iter(steps)

            def readable(self):
                return True

            def readinto(self, buf):
                for wait_secs, payload in self._steps:
                    if wait_secs > 0:
                        proc.clock.advance(wait_secs)
                    if proc.returncode is not None:
                        return 0
                    if payload:
                        buf[:len(payload)] = payload
                        return len(payload)
                if proc.returncode is None:
                    if proc.write_output:
                        proc.output_path.write_text(json.dumps({
                            "result": {"language": "en"},
                            "transcription": [{"text": "hello", "offsets": {"from": 100, "to": 400}}],
                        }), encoding="utf-8")
                    proc.returncode = proc.final_rc
                return 0

        self.stdout = io.TextIOWrapper(io.BufferedReader(_OutStream()), encoding="utf-8", errors="replace")
        self.stderr = io.StringIO(stderr_text)

    def poll(self):
        return self.returncode

    def wait(self, timeout=None):
        return self.returncode

    def stop(self, _process, **_kwargs):
        if self.returncode is None:
            self.returncode = -9
            self.stopped_at = self.clock.now


class _DurationOnlyAudio:
    def __init__(self, seconds):
        self.samples = round(seconds * 16000)

    def __len__(self):
        return self.samples


class PreparerAsrLimitTests(unittest.TestCase):
    def test_primary_and_each_fallback_receive_same_bounded_audio(self):
        audio=np.ones(80*16000,dtype=np.float32)*.1; before=audio.copy()
        for selected in ('primary','cpp','whisperx'):
            with self.subTest(selected=selected):
                observed=[]
                def provider(name):
                    def transcribe(samples,*args,**kwargs):
                        observed.append((name,len(samples)))
                        if name!=selected:raise RuntimeError('fixture backend failed')
                        return ([{'word':'hello','start':0.0,'end':1.0}],'en')
                    return transcribe
                with patch.object(zanoba_preparer_runtime,'TRANSFORMERS_WHISPER_AVAILABLE',True), \
                     patch.object(zanoba_preparer_runtime,'WHISPER_CPP_AVAILABLE',True),patch.object(zanoba_preparer_runtime,'WHISPERX_AVAILABLE',True), \
                     patch.object(zanoba_preparer_transcription,'transcribe_with_wav2vec2',side_effect=provider('primary')), \
                     patch.object(zanoba_preparer_transcription,'transcribe_with_whisper_cpp',side_effect=provider('cpp')), \
                     patch.object(zanoba_preparer_transcription,'transcribe_with_whisperx_cpu',side_effect=provider('whisperx')):
                    words,language=preparer.choose_and_transcribe(audio,'cpu','en',limit=1)
                self.assertEqual('en',language);self.assertEqual('hello',words[0]['word'])
                self.assertTrue(observed)
                self.assertTrue(all(count==30*16000 for _name,count in observed),observed)
                self.assertTrue(np.array_equal(before,audio))

    def test_limits_use_existing_window_overlap_and_reject_invalid_values_before_loading(self):
        for limit,wanted in ((None,80),(1,30),(2,57),(3,80)):
            self.assertEqual(wanted*16000,preparer.get_asr_sample_count(80*16000,16000,limit))
        for limit in (0,-1,True,1.5):
            with self.subTest(limit=limit),patch.object(zanoba_preparer_transcription,'transcribe_with_wav2vec2') as backend:
                with self.assertRaises(ValueError):preparer.choose_and_transcribe(np.zeros(16000),'cpu','en',limit)
                backend.assert_not_called()
            with self.subTest(direct=limit),self.assertRaises(ValueError):
                preparer.transcribe_with_wav2vec2(np.zeros(16000),'en',limit)

    def test_actual_asr_phase_bounds_detection_diarization_and_fallback_but_keeps_full_scratch(self):
        for mode in ('explicit','auto_multi','auto_single','unlimited'):
            with self.subTest(mode=mode),tempfile.TemporaryDirectory() as tmp:
                root=Path(tmp);audio=root/'book.wav'
                sf.write(audio,np.ones(60*24000,dtype=np.float32)*.1,24000,subtype='PCM_16')
                original=audio.read_bytes(); paths=[]; spans=[]; calls=[]; lock_fds=[]
                def resample(data,orig_sr,target_sr):
                    indices=np.arange(round(len(data)*target_sr/orig_sr))*orig_sr/target_sr
                    return np.interp(indices,np.arange(len(data)),data).astype(np.float32)
                def detect(path,*args,**kwargs):
                    paths.append(str(Path(path).resolve()));spans.append(('detect',sf.info(path).duration,kwargs['duration_secs']))
                    return (mode=='auto_multi',[],None)
                def diarize(path,*args,**kwargs):
                    paths.append(str(Path(path).resolve()));spans.append(('diarize',sf.info(path).duration,None))
                    return [{'speaker':'speaker','start':0.0,'end':1.0}]
                def primary(samples,*args,**kwargs):
                    calls.append(('primary',len(samples)));raise RuntimeError('fixture primary failed')
                def fallback(samples,*args,**kwargs):
                    calls.append(('fallback',len(samples)))
                    return ([{'word':'hello','start':0.0,'end':1.0}],'en')
                original_acquire=preparer.acquire_run_lock
                def acquire(path):
                    fd=original_acquire(path);lock_fds.append(fd);return fd
                argv=['preparer','--audio',str(audio),'--phase','asr','--hf-token','fixture',
                      '--diarize' if mode in ('explicit','unlimited') else '--auto-detect-speakers']
                if mode!='unlimited':argv.extend(['--limit','1'])
                previous=Path.cwd()
                existing_handlers=list(preparer.logger.handlers)
                try:
                    os.chdir(root)
                    with contextlib.ExitStack() as stack:
                        stack.enter_context(patch.object(sys,'argv',argv))
                        stack.enter_context(patch.object(preparer,'acquire_run_lock',side_effect=acquire))
                        stack.enter_context(patch.object(zanoba_preparer_runtime,'_lazy_import_torch'))
                        stack.enter_context(patch.object(zanoba_preparer_runtime,'resolve_cuda_device',return_value='cpu'))
                        stack.enter_context(patch.multiple(zanoba_preparer_runtime,log_torch_info=DEFAULT,log_gpu_stats=DEFAULT))
                        mocks=stack.enter_context(patch.multiple(preparer,warn_if_audio_is_cut=DEFAULT))
                        stack.enter_context(patch.object(preparer,'validate_inputs',return_value=90.0))
                        stack.enter_context(patch.object(zanoba_preparer_runtime,'clear_vram'))
                        stack.enter_context(patch.object(zanoba_preparer_runtime,'_lazy_import_librosa',return_value=SimpleNamespace(
                            load=lambda path,**kwargs:sf.read(path,dtype='float32'),resample=resample)))
                        stack.enter_context(patch.object(preparer,'detect_speaker_count',side_effect=detect))
                        stack.enter_context(patch.object(preparer,'diarize_audio',side_effect=diarize))
                        stack.enter_context(patch.object(zanoba_preparer_runtime,'TRANSFORMERS_WHISPER_AVAILABLE',True))
                        stack.enter_context(patch.object(zanoba_preparer_runtime,'WHISPER_CPP_AVAILABLE',True))
                        stack.enter_context(patch.object(zanoba_preparer_transcription,'get_missing_speaker_packages',return_value=[]))
                        stack.enter_context(patch.object(zanoba_preparer_transcription,'transcribe_with_wav2vec2',side_effect=primary))
                        stack.enter_context(patch.object(zanoba_preparer_transcription,'transcribe_with_whisper_cpp',side_effect=fallback))
                        stack.enter_context(contextlib.redirect_stdout(io.StringIO()))
                        self.assertEqual(0,preparer.main())
                finally:
                    os.chdir(previous)
                    for fd in lock_fds:os.close(fd)
                    for handler in list(preparer.logger.handlers):
                        if handler not in existing_handlers:
                            preparer.logger.removeHandler(handler)
                            handler.close()
                mocks['warn_if_audio_is_cut'].assert_called_once_with(90.0,60.0,str(audio))
                # The annotation phase repeats the warning from this record.
                self.assertEqual(90.0,json.loads((root/'dataset_temp/asr_segments.json').read_text())['expected_duration'])
                wanted=60 if mode=='unlimited' else 30
                self.assertTrue(spans)
                self.assertTrue(all(duration==wanted for _name,duration,_hint in spans),spans)
                self.assertTrue(all(hint in (None,wanted) for _name,_duration,hint in spans),spans)
                self.assertEqual([('primary',wanted*16000),('fallback',wanted*16000)],calls)
                self.assertEqual(60,sf.info(root/'dataset_temp/audio_24k_scratch.wav').duration)
                self.assertEqual(original,audio.read_bytes())
                self.assertTrue(all(Path(path).exists() == (mode=='unlimited') for path in paths))
                report=json.loads((root/'dataset_temp/asr_segments.json').read_text())
                self.assertEqual('hello',report['word_segments'][0]['word'])
                self.assertEqual(60,report['audio_duration'])
                self.assertEqual(mode!='auto_single',(root/'dataset_temp/diarization.json').exists())


class WhisperCppWatchdogAndImportTests(unittest.TestCase):
    def test_whisper_cpp_slow_cpu_progress_runs_past_old_2x_wall_clock_cap(self):
        """#4013: a 2-hour audiobook taking 6 hours with live progress must complete, not hit a 4-hour 2x kill."""
        clock = _SimulatedClock()
        # 2 hours of audio; 12 segments spaced 30 simulated minutes apart = 6 hours total (> 2x = 4h, > 1h silence limit).
        steps = [
            (30 * 60, f"[{(idx * 10) // 60:02d}:{(idx * 10) % 60:02d}:00.000 --> {((idx + 1) * 10) // 60:02d}:{((idx + 1) * 10) % 60:02d}:00.000] word\n".encode())
            for idx in range(12)
        ]
        holder = {}

        def fake_start(command, **_kwargs):
            output_path = command[command.index("--output-file") + 1] + ".json"
            proc = _ScriptedWhisperProcess(clock, steps, output_path)
            holder["proc"] = proc
            return proc

        with patch.object(zanoba_preparer_runtime, "WHISPER_CPP_AVAILABLE", True), \
                patch.object(zanoba_preparer_runtime, "WHISPER_CPP_BIN", "/bin/whisper"), \
                patch.object(zanoba_preparer_runtime, "WHISPER_CPP_MODEL", "/models/small"), \
                patch.object(preparer.sf, "write"), \
                patch.object(zanoba_preparer_transcription, "threading", clock.threading), \
                patch.object(zanoba_preparer_transcription, "time", clock.time), \
                patch.object(zanoba_preparer_transcription, "start_owned_subprocess", side_effect=fake_start), \
                patch.object(zanoba_preparer_transcription, "stop_owned_subprocess", side_effect=lambda p, **k: p.stop(p, **k)):
            words, language = preparer.transcribe_with_whisper_cpp(_DurationOnlyAudio(2 * 3600), "en")

        self.assertEqual("en", language)
        self.assertEqual([{"word": "hello", "start": 0.1, "end": 0.4}], words)
        self.assertIsNone(holder["proc"].stopped_at)
        self.assertGreaterEqual(clock.now, 6 * 3600)

    def test_whisper_cpp_silent_hang_is_killed_by_watchdog_and_cleans_temp_dir(self):
        """#4013: a silent stalled whisper.cpp process is killed after the silence limit and removes scratch files."""
        script = (
            "import pathlib, subprocess, sys, time\n"
            "child = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(60)'])\n"
            "pathlib.Path(sys.argv[1]).write_text(str(child.pid), encoding='utf-8')\n"
            "out = sys.argv[sys.argv.index('--output-file') + 1] + '.json'\n"
            "pathlib.Path(out).write_text('{partial', encoding='utf-8')\n"
            "time.sleep(60)\n"
        )
        with tempfile.TemporaryDirectory() as tmp:
            pid_file = Path(tmp) / "grandchild.pid"
            pcm_paths = []
            real_start = preparer.start_owned_subprocess

            def launch(command, **kwargs):
                pcm_paths.append(Path(command[command.index("--file") + 1]))
                return real_start(
                    [sys.executable, "-u", "-c", script, str(pid_file), *command[1:]],
                    **kwargs,
                )

            with patch.object(zanoba_preparer_runtime, "WHISPER_CPP_AVAILABLE", True), \
                    patch.object(zanoba_preparer_runtime, "WHISPER_CPP_BIN", "/bin/whisper"), \
                    patch.object(zanoba_preparer_runtime, "WHISPER_CPP_MODEL", "/models/small"), \
                    patch.object(zanoba_preparer_transcription, "WHISPER_CPP_SILENCE_LIMIT_SECONDS", 0.35), \
                    patch.object(zanoba_preparer_transcription, "WHISPER_CPP_WATCHDOG_INTERVAL_SECONDS", 0.05), \
                    patch.object(zanoba_preparer_transcription, "start_owned_subprocess", side_effect=launch):
                with self.assertRaises(subprocess.TimeoutExpired) as caught:
                    preparer.transcribe_with_whisper_cpp(np.zeros(16000, dtype=np.float32), "en")

            self.assertEqual(0.35, caught.exception.timeout)
            self.assertTrue(pcm_paths)
            self.assertTrue(all(not path.parent.exists() for path in pcm_paths))
            if pid_file.exists():
                grandchild_pid = int(pid_file.read_text(encoding="utf-8").strip())
                deadline = time.monotonic() + 5.0
                alive = True
                while time.monotonic() < deadline:
                    try:
                        os.kill(grandchild_pid, 0)
                    except OSError:
                        alive = False
                        break
                    time.sleep(0.05)
                self.assertFalse(alive, f"Grandchild PID {grandchild_pid} survived watchdog kill")

    def test_whisper_cpp_repeating_same_timestamp_without_advancing_is_killed(self):
        """#4013: repeating identical timestamps without progress must still trigger the silence watchdog."""
        clock = _SimulatedClock()
        steps = [
            (20 * 60, b"[00:10:00.000 --> 00:10:01.000] stuck\n")
            for _ in range(10)
        ]
        holder = {}

        def fake_start(command, **_kwargs):
            output_path = command[command.index("--output-file") + 1] + ".json"
            proc = _ScriptedWhisperProcess(clock, steps, output_path, write_output=False)
            holder["proc"] = proc
            return proc

        with patch.object(zanoba_preparer_runtime, "WHISPER_CPP_AVAILABLE", True), \
                patch.object(zanoba_preparer_runtime, "WHISPER_CPP_BIN", "/bin/whisper"), \
                patch.object(zanoba_preparer_runtime, "WHISPER_CPP_MODEL", "/models/small"), \
                patch.object(preparer.sf, "write"), \
                patch.object(zanoba_preparer_transcription, "threading", clock.threading), \
                patch.object(zanoba_preparer_transcription, "time", clock.time), \
                patch.object(zanoba_preparer_transcription, "start_owned_subprocess", side_effect=fake_start), \
                patch.object(zanoba_preparer_transcription, "stop_owned_subprocess", side_effect=lambda p, **k: p.stop(p, **k)):
            with self.assertRaises(subprocess.TimeoutExpired):
                preparer.transcribe_with_whisper_cpp(_DurationOnlyAudio(3600), "en")

        self.assertIsNotNone(holder["proc"].stopped_at)
        self.assertLessEqual(holder["proc"].stopped_at, 2 * 3600)

    def test_whisper_cpp_real_slow_live_process_completes_past_silence_limit(self):
        """#4013: a real subprocess emitting advancing progress past the silence limit completes cleanly."""
        script = (
            "import json, sys, time\n"
            "out = sys.argv[sys.argv.index('--output-file') + 1] + '.json'\n"
            "for idx in range(1, 8):\n"
            "    time.sleep(0.1)\n"
            "    print(f'[00:00:0{idx - 1}.000 --> 00:00:0{idx}.000] word{idx}', flush=True)\n"
            "with open(out, 'w', encoding='utf-8') as f:\n"
            "    json.dump({'result': {'language': 'en'}, 'transcription': [\n"
            "        {'text': 'slow', 'offsets': {'from': 0, 'to': 500}}]}, f)\n"
        )
        real_start = preparer.start_owned_subprocess

        def launch(command, **kwargs):
            return real_start([sys.executable, "-u", "-c", script, *command[1:]], **kwargs)

        with patch.object(zanoba_preparer_runtime, "WHISPER_CPP_AVAILABLE", True), \
                patch.object(zanoba_preparer_runtime, "WHISPER_CPP_BIN", "/bin/whisper"), \
                patch.object(zanoba_preparer_runtime, "WHISPER_CPP_MODEL", "/models/small"), \
                patch.object(zanoba_preparer_transcription, "WHISPER_CPP_SILENCE_LIMIT_SECONDS", 0.35), \
                patch.object(zanoba_preparer_transcription, "WHISPER_CPP_WATCHDOG_INTERVAL_SECONDS", 0.05), \
                patch.object(zanoba_preparer_transcription, "start_owned_subprocess", side_effect=launch):
            words, language = preparer.transcribe_with_whisper_cpp(np.zeros(1600, dtype=np.float32), "en")

        self.assertEqual("en", language)
        self.assertEqual([{"word": "slow", "start": 0.0, "end": 0.5}], words)

    def test_whisper_cpp_cancellation_stops_owned_process_and_cleans_scratch(self):
        """#4013: KeyboardInterrupt stops the running whisper.cpp subprocess and cleans its temp folder."""
        script = (
            "import pathlib, sys, time\n"
            "pathlib.Path(sys.argv[1]).write_text('ready', encoding='utf-8')\n"
            "time.sleep(60)\n"
        )
        with tempfile.TemporaryDirectory() as tmp:
            ready_file = Path(tmp) / "ready"
            pcm_paths = []
            started_procs = []
            real_start = preparer.start_owned_subprocess

            def launch(command, **kwargs):
                pcm_paths.append(Path(command[command.index("--file") + 1]))
                proc = real_start(
                    [sys.executable, "-u", "-c", script, str(ready_file), *command[1:]],
                    **kwargs,
                )
                started_procs.append(proc)
                return proc

            def interrupt_on_join(self_thread, timeout=None):
                deadline = time.monotonic() + 5.0
                while not ready_file.exists() and time.monotonic() < deadline:
                    time.sleep(0.02)
                raise KeyboardInterrupt("user cancelled")

            orig_join = threading.Thread.join
            triggered = []

            def maybe_interrupt(self_thread, timeout=None):
                if not triggered and self_thread is not threading.current_thread():
                    triggered.append(True)
                    return interrupt_on_join(self_thread, timeout=timeout)
                return orig_join(self_thread, timeout=timeout)

            with patch.object(zanoba_preparer_runtime, "WHISPER_CPP_AVAILABLE", True), \
                    patch.object(zanoba_preparer_runtime, "WHISPER_CPP_BIN", "/bin/whisper"), \
                    patch.object(zanoba_preparer_runtime, "WHISPER_CPP_MODEL", "/models/small"), \
                    patch.object(zanoba_preparer_transcription, "start_owned_subprocess", side_effect=launch), \
                    patch.object(threading.Thread, "join", maybe_interrupt):
                with self.assertRaises(KeyboardInterrupt):
                    preparer.transcribe_with_whisper_cpp(np.zeros(16000, dtype=np.float32), "en")

            self.assertTrue(started_procs)
            self.assertIsNotNone(started_procs[0].poll())
            self.assertTrue(pcm_paths)
            self.assertTrue(all(not path.parent.exists() for path in pcm_paths))

    def test_preparer_starts_when_whisperx_import_raises_torchaudio_attribute_error(self):
        """#4014 (bare-Python safe): incompatible whisperx raising AttributeError must not crash import."""
        with tempfile.TemporaryDirectory() as tmp:
            fake_site = Path(tmp)
            pkg = fake_site / "whisperx"
            pkg.mkdir()
            (pkg / "__init__.py").write_text("", encoding="utf-8")
            (pkg / "asr.py").write_text(
                "raise AttributeError(\"module 'torchaudio' has no attribute 'set_audio_backend'\")\n",
                encoding="utf-8",
            )
            (pkg / "alignment.py").write_text("", encoding="utf-8")
            probe = (
                "import io, logging, sys\n"
                f"sys.path.insert(0, {str(fake_site)!r})\n"
                f"sys.path.insert(1, {str(ROOT)!r})\n"
                "buf = io.StringIO()\n"
                "handler = logging.StreamHandler(buf)\n"
                "logging.getLogger('alexandria').addHandler(handler)\n"
                "import alexandria_preparer_rocm_compatible as p\n"
                "print('AVAIL=', p.WHISPERX_AVAILABLE)\n"
                "print('ASR_NONE=', p.whisperx_asr is None)\n"
                "print('ALIGN_NONE=', p.whisperx_alignment is None)\n"
                "print('LOGS=', buf.getvalue())\n"
            )
            env = {**os.environ, "PYTHONUTF8": "1"}
            result = subprocess.run(
                [sys.executable, "-c", probe],
                capture_output=True, text=True, encoding="utf-8", errors="replace",
                env=env, timeout=60, check=False,
            )
            self.assertEqual(0, result.returncode, result.stderr + result.stdout)
            self.assertIn("AVAIL= False", result.stdout)
            self.assertIn("ASR_NONE= True", result.stdout)
            self.assertIn("ALIGN_NONE= True", result.stdout)
            self.assertIn("set_audio_backend", result.stdout + result.stderr)

    def test_whisperx_partial_alignment_failure_resets_whisperx_asr_to_none(self):
        """#4014 (kills I19): if whisperx.asr imports but whisperx.alignment fails, whisperx_asr is reset to None."""
        with tempfile.TemporaryDirectory() as tmp:
            fake_site = Path(tmp)
            pkg = fake_site / "whisperx"
            pkg.mkdir()
            (pkg / "__init__.py").write_text("", encoding="utf-8")
            (pkg / "asr.py").write_text("LOADED = True\n", encoding="utf-8")
            (pkg / "alignment.py").write_text("raise AttributeError('broken alignment')\n", encoding="utf-8")
            probe = (
                "import sys\n"
                f"sys.path.insert(0, {str(fake_site)!r})\n"
                f"sys.path.insert(1, {str(ROOT)!r})\n"
                "import alexandria_preparer_rocm_compatible as p\n"
                "print('AVAIL=', p.WHISPERX_AVAILABLE)\n"
                "print('ASR_NONE=', p.whisperx_asr is None)\n"
                "print('ALIGN_NONE=', p.whisperx_alignment is None)\n"
            )
            env = {**os.environ, "PYTHONUTF8": "1"}
            result = subprocess.run(
                [sys.executable, "-c", probe],
                capture_output=True, text=True, encoding="utf-8", errors="replace",
                env=env, timeout=60, check=False,
            )
            self.assertEqual(0, result.returncode, result.stderr + result.stdout)
            self.assertIn("AVAIL= False", result.stdout)
            self.assertIn("ASR_NONE= True", result.stdout)
            self.assertIn("ALIGN_NONE= True", result.stdout)

    def test_whisper_cpp_leading_space_repeating_timestamp_is_killed(self):
        """#4013 finding 2: leading-whitespace repeated timestamps (even with varying text) must not defeat the watchdog."""
        events = []
        last = deque(maxlen=5)
        with patch.object(preparer.logger, "info") as info:
            preparer.log_whisper_cpp_progress(
                [f"  [00:10:00.000 --> 00:10:01.000] stuck-{idx}\n" for idx in range(10)],
                3600,
                last,
                on_activity=lambda: events.append(1),
            )
        self.assertEqual(1, len(events))
        self.assertEqual(1, info.call_count)

        clock = _SimulatedClock()
        steps = [
            (20 * 60, f"  [00:10:00.000 --> 00:10:01.000] stuck-{idx}\n".encode())
            for idx in range(10)
        ]
        holder = {}

        def fake_start(command, **_kwargs):
            output_path = command[command.index("--output-file") + 1] + ".json"
            proc = _ScriptedWhisperProcess(clock, steps, output_path, write_output=False)
            holder["proc"] = proc
            return proc

        with patch.object(zanoba_preparer_runtime, "WHISPER_CPP_AVAILABLE", True), \
                patch.object(zanoba_preparer_runtime, "WHISPER_CPP_BIN", "/bin/whisper"), \
                patch.object(zanoba_preparer_runtime, "WHISPER_CPP_MODEL", "/models/small"), \
                patch.object(preparer.sf, "write"), \
                patch.object(zanoba_preparer_transcription, "threading", clock.threading), \
                patch.object(zanoba_preparer_transcription, "time", clock.time), \
                patch.object(zanoba_preparer_transcription, "start_owned_subprocess", side_effect=fake_start), \
                patch.object(zanoba_preparer_transcription, "stop_owned_subprocess", side_effect=lambda p, **k: p.stop(p, **k)):
            with self.assertRaises(subprocess.TimeoutExpired):
                preparer.transcribe_with_whisper_cpp(_DurationOnlyAudio(3600), "en")
        self.assertIsNotNone(holder["proc"].stopped_at)

    def test_whisper_cpp_fractional_ms_non_timestamp_and_blank_stdout_activity(self):
        """#4013 (kills I21, I22, I23): sub-second progress and distinct text count; blank/repeating stdout does not."""
        ms_events = []
        preparer.log_whisper_cpp_progress(
            [
                "[00:00:01.100 --> 00:00:01.200] one\n",
                "[00:00:01.200 --> 00:00:01.500] two\n",
                "[00:00:01.500 --> 00:00:01.900] three\n",
            ],
            60,
            deque(maxlen=5),
            on_activity=lambda: ms_events.append(1),
        )
        self.assertEqual(3, len(ms_events))

        text_events = []
        preparer.log_whisper_cpp_progress(
            ["loading model\n", "decoding chunk 1\n", "decoding chunk 2\n"],
            60,
            deque(maxlen=5),
            on_activity=lambda: text_events.append(1),
        )
        self.assertEqual(3, len(text_events))

        repeat_text_events = []
        preparer.log_whisper_cpp_progress(
            ["retrying...\n"] * 20,
            60,
            deque(maxlen=5),
            on_activity=lambda: repeat_text_events.append(1),
        )
        self.assertEqual(1, len(repeat_text_events))

        blank_events = []
        preparer.log_whisper_cpp_progress(
            ["\n", "   \n", "\t\r\n"],
            60,
            deque(maxlen=5),
            on_activity=lambda: blank_events.append(1),
        )
        self.assertEqual(0, len(blank_events))

        # Blank lines emitted periodically must still time out under the watchdog.
        clock = _SimulatedClock()
        steps = [(20 * 60, b"   \n") for _ in range(10)]
        with patch.object(zanoba_preparer_runtime, "WHISPER_CPP_AVAILABLE", True), \
                patch.object(zanoba_preparer_runtime, "WHISPER_CPP_BIN", "/bin/whisper"), \
                patch.object(zanoba_preparer_runtime, "WHISPER_CPP_MODEL", "/models/small"), \
                patch.object(preparer.sf, "write"), \
                patch.object(zanoba_preparer_transcription, "threading", clock.threading), \
                patch.object(zanoba_preparer_transcription, "time", clock.time), \
                patch.object(
                    zanoba_preparer_transcription, "start_owned_subprocess",
                    side_effect=lambda cmd, **_k: _ScriptedWhisperProcess(
                        clock, steps, cmd[cmd.index("--output-file") + 1] + ".json", write_output=False
                    ),
                ), \
                patch.object(zanoba_preparer_transcription, "stop_owned_subprocess", side_effect=lambda p, **k: p.stop(p, **k)):
            with self.assertRaises(subprocess.TimeoutExpired):
                preparer.transcribe_with_whisper_cpp(_DurationOnlyAudio(3600), "en")

    def test_whisper_cpp_stderr_tail_trim_distinct_activity_and_repeating_noise_kill(self):
        """#4013 finding 4 (kills I24, I25): stderr trims tail, counts distinct lines, and rejects repeating noise."""
        # 1. Tail trimming bounds retained chars near _WHISPER_CPP_STDERR_TAIL_CHARS (kills I24).
        tail_chunks = deque()
        huge_lines = "".join(f"line-{idx:04d}-" + ("x" * 1000) + "\n" for idx in range(80))
        preparer._collect_whisper_cpp_stderr(io.StringIO(huge_lines), tail_chunks)
        retained = "".join(tail_chunks)
        self.assertLess(len(retained), preparer._WHISPER_CPP_STDERR_TAIL_CHARS + 2048)
        self.assertIn("line-0079-", retained)
        self.assertNotIn("line-0000-", retained)

        # 2. Distinct non-blank stderr lines count as activity (kills I25); repeating noise fires only once.
        distinct_events = []
        preparer._collect_whisper_cpp_stderr(
            io.StringIO("progress = 10%\nprogress = 20%\nprogress = 30%\n"),
            deque(),
            on_activity=lambda: distinct_events.append(1),
        )
        self.assertEqual(3, len(distinct_events))

        noisy_events = []
        preparer._collect_whisper_cpp_stderr(
            io.StringIO("warning: retrying segment\n" * 40),
            deque(),
            on_activity=lambda: noisy_events.append(1),
        )
        self.assertEqual(1, len(noisy_events))

        # 3. Live subprocess emitting repeating stderr noise is killed by the watchdog.
        script = (
            "import sys, time\n"
            "for _ in range(50):\n"
            "    print('warning: retrying segment', file=sys.stderr, flush=True)\n"
            "    time.sleep(0.05)\n"
        )
        real_start = preparer.start_owned_subprocess
        with patch.object(zanoba_preparer_runtime, "WHISPER_CPP_AVAILABLE", True), \
                patch.object(zanoba_preparer_runtime, "WHISPER_CPP_BIN", "/bin/whisper"), \
                patch.object(zanoba_preparer_runtime, "WHISPER_CPP_MODEL", "/models/small"), \
                patch.object(zanoba_preparer_transcription, "WHISPER_CPP_SILENCE_LIMIT_SECONDS", 0.35), \
                patch.object(zanoba_preparer_transcription, "WHISPER_CPP_WATCHDOG_INTERVAL_SECONDS", 0.05), \
                patch.object(
                    zanoba_preparer_transcription, "start_owned_subprocess",
                    side_effect=lambda cmd, **kw: real_start(
                        [sys.executable, "-u", "-c", script, *cmd[1:]], **kw
                    ),
                ):
            with self.assertRaises(subprocess.TimeoutExpired):
                preparer.transcribe_with_whisper_cpp(np.zeros(1600, dtype=np.float32), "en")

    def test_whisper_cpp_clean_exit_race_and_hanging_grandchild(self):
        """#4013 finding 3: clean exit at the silence boundary succeeds, while a hanging grandchild still times out."""
        # 1. Clean exit right before watchdog fires must not raise spurious TimeoutExpired.
        clean_script = (
            "import json, sys\n"
            "out = sys.argv[sys.argv.index('--output-file') + 1] + '.json'\n"
            "open(out, 'w', encoding='utf-8').write(json.dumps({\n"
            "    'result': {'language': 'en'},\n"
            "    'transcription': [{'text': 'done', 'offsets': {'from': 0, 'to': 100}}],\n"
            "}))\n"
        )
        real_start = preparer.start_owned_subprocess
        orig_join = preparer._join_thread_interruptible
        join_calls = [0]

        def delayed_join(thread):
            orig_join(thread)
            join_calls[0] += 1
            if join_calls[0] == 2:
                time.sleep(0.5)

        with patch.object(zanoba_preparer_runtime, "WHISPER_CPP_AVAILABLE", True), \
                patch.object(zanoba_preparer_runtime, "WHISPER_CPP_BIN", "/bin/whisper"), \
                patch.object(zanoba_preparer_runtime, "WHISPER_CPP_MODEL", "/models/small"), \
                patch.object(zanoba_preparer_transcription, "WHISPER_CPP_SILENCE_LIMIT_SECONDS", 0.35), \
                patch.object(zanoba_preparer_transcription, "WHISPER_CPP_WATCHDOG_INTERVAL_SECONDS", 0.05), \
                patch.object(
                    zanoba_preparer_transcription, "start_owned_subprocess",
                    side_effect=lambda cmd, **kw: real_start(
                        [sys.executable, "-u", "-c", clean_script, *cmd[1:]], **kw
                    ),
                ), \
                patch.object(zanoba_preparer_transcription, "_join_thread_interruptible", side_effect=delayed_join):
            words, lang = preparer.transcribe_with_whisper_cpp(np.zeros(1600, dtype=np.float32), "en")
        self.assertEqual("en", lang)
        self.assertEqual([{"word": "done", "start": 0.0, "end": 0.1}], words)

        # 2. A hanging grandchild holding stdout open after parent exit must still time out and be reaped.
        with tempfile.TemporaryDirectory() as tmp:
            gc_pid_file = Path(tmp) / "gc.pid"
            gc_script = (
                "import json, os, pathlib, subprocess, sys\n"
                "gc = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(60)'], "
                "start_new_session=(os.name == 'posix'))\n"
                "pathlib.Path(sys.argv[1]).write_text(str(gc.pid), encoding='utf-8')\n"
                "out = sys.argv[sys.argv.index('--output-file') + 1] + '.json'\n"
                "open(out, 'w', encoding='utf-8').write(json.dumps({\n"
                "    'result': {'language': 'en'},\n"
                "    'transcription': [{'text': 'ok', 'offsets': {'from': 0, 'to': 100}}],\n"
                "}))\n"
            )
            with patch.object(zanoba_preparer_runtime, "WHISPER_CPP_AVAILABLE", True), \
                    patch.object(zanoba_preparer_runtime, "WHISPER_CPP_BIN", "/bin/whisper"), \
                    patch.object(zanoba_preparer_runtime, "WHISPER_CPP_MODEL", "/models/small"), \
                    patch.object(zanoba_preparer_transcription, "WHISPER_CPP_SILENCE_LIMIT_SECONDS", 0.35), \
                    patch.object(zanoba_preparer_transcription, "WHISPER_CPP_WATCHDOG_INTERVAL_SECONDS", 0.05), \
                    patch.object(
                        zanoba_preparer_transcription, "start_owned_subprocess",
                        side_effect=lambda cmd, **kw: real_start(
                            [sys.executable, "-u", "-c", gc_script, str(gc_pid_file), *cmd[1:]], **kw
                        ),
                    ):
                with self.assertRaises(subprocess.TimeoutExpired):
                    preparer.transcribe_with_whisper_cpp(np.zeros(1600, dtype=np.float32), "en")
            gc_pid = int(gc_pid_file.read_text(encoding="utf-8").strip())
            deadline = time.monotonic() + 5.0
            alive = True
            while time.monotonic() < deadline:
                try:
                    os.kill(gc_pid, 0)
                except OSError:
                    alive = False
                    break
                time.sleep(0.05)
            self.assertFalse(alive, f"Grandchild PID {gc_pid} survived watchdog kill")

    def test_whisper_cpp_whitespace_only_stderr_falls_back_to_stdout_last_lines(self):
        """#4013 finding 5: whitespace-only stderr must not hide stdout last_lines on failure."""
        failed = SimpleNamespace(
            pid=1,
            returncode=3,
            stdout=io.StringIO("[00:00:00.000 --> 00:00:01.000] last spoken line\n"),
            stderr=io.StringIO("   \n\t  \n"),
            poll=lambda: 3,
            wait=lambda timeout=None: 3,
        )
        with patch.object(zanoba_preparer_runtime, "WHISPER_CPP_AVAILABLE", True), \
                patch.object(zanoba_preparer_runtime, "WHISPER_CPP_BIN", "/bin/whisper"), \
                patch.object(zanoba_preparer_runtime, "WHISPER_CPP_MODEL", "/models/small"), \
                patch.object(zanoba_preparer_transcription, "start_owned_subprocess", return_value=failed):
            with self.assertRaises(RuntimeError) as caught:
                preparer.transcribe_with_whisper_cpp(np.zeros(1600, dtype=np.float32), "en")
        self.assertIn("exited with code 3", str(caught.exception))
        self.assertIn("last spoken line", str(caught.exception))

    def test_whisper_cpp_watchdog_forces_stop_and_cancel_passes_interrupt_true(self):
        """#4013 (kills I27, I28): watchdog calls force_after_grace=True and KeyboardInterrupt passes interrupt=True."""
        # 1. Watchdog timeout passes force_after_grace=True (kills I27).
        clock = _SimulatedClock()
        watchdog_calls = []

        def record_watchdog_stop(proc, **kwargs):
            watchdog_calls.append(kwargs)
            proc.stop(proc, **kwargs)

        with patch.object(zanoba_preparer_runtime, "WHISPER_CPP_AVAILABLE", True), \
                patch.object(zanoba_preparer_runtime, "WHISPER_CPP_BIN", "/bin/whisper"), \
                patch.object(zanoba_preparer_runtime, "WHISPER_CPP_MODEL", "/models/small"), \
                patch.object(preparer.sf, "write"), \
                patch.object(zanoba_preparer_transcription, "threading", clock.threading), \
                patch.object(zanoba_preparer_transcription, "time", clock.time), \
                patch.object(
                    zanoba_preparer_transcription, "start_owned_subprocess",
                    side_effect=lambda cmd, **_k: _ScriptedWhisperProcess(
                        clock, [(2 * 3600, b"")], cmd[cmd.index("--output-file") + 1] + ".json", write_output=False
                    ),
                ), \
                patch.object(zanoba_preparer_transcription, "stop_owned_subprocess", side_effect=record_watchdog_stop):
            with self.assertRaises(subprocess.TimeoutExpired):
                preparer.transcribe_with_whisper_cpp(_DurationOnlyAudio(3600), "en")

        self.assertEqual(1, len(watchdog_calls))
        self.assertIs(True, watchdog_calls[0].get("force_after_grace"))

        # 2. KeyboardInterrupt passes interrupt=True and force_after_grace=True (kills I28).
        cancel_calls = []
        fake_proc = SimpleNamespace(
            pid=1,
            returncode=None,
            stdout=io.StringIO(""),
            stderr=io.StringIO(""),
            poll=lambda: fake_proc.returncode,
            wait=lambda timeout=None: fake_proc.returncode,
        )

        def record_cancel_stop(_proc, **kwargs):
            cancel_calls.append(kwargs)
            fake_proc.returncode = -2

        with patch.object(zanoba_preparer_runtime, "WHISPER_CPP_AVAILABLE", True), \
                patch.object(zanoba_preparer_runtime, "WHISPER_CPP_BIN", "/bin/whisper"), \
                patch.object(zanoba_preparer_runtime, "WHISPER_CPP_MODEL", "/models/small"), \
                patch.object(zanoba_preparer_transcription, "start_owned_subprocess", return_value=fake_proc), \
                patch.object(zanoba_preparer_transcription, "stop_owned_subprocess", side_effect=record_cancel_stop), \
                patch.object(zanoba_preparer_transcription, "_join_thread_interruptible", side_effect=KeyboardInterrupt("cancelled")):
            with self.assertRaises(KeyboardInterrupt):
                preparer.transcribe_with_whisper_cpp(np.zeros(1600, dtype=np.float32), "en")

        self.assertEqual(1, len(cancel_calls))
        self.assertIs(True, cancel_calls[0].get("interrupt"))
        self.assertIs(True, cancel_calls[0].get("force_after_grace"))
