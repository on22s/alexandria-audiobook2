"""Preflight checks for the standalone batch preparer wrapper."""

import sys
import os
import json
import tempfile
import unittest
import zipfile
import wave
from datetime import datetime
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import alexandria_batch_processor as batch
import io
from tests.batch_mock_support import adapt_owner_fixture


class BatchProcessorPreflightTests(unittest.TestCase):
    def setUp(self):
        adapt_owner_fixture(self)
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.model = self.root / "model.gguf"
        self.model.touch()
        # These child/source fixtures use empty audio; pin duration so the
        # newly required metadata probe does not run through their Popen stubs.
        duration = patch.object(batch, "get_audio_duration_seconds", return_value=3600)
        duration.start()
        self.addCleanup(duration.stop)

    def test_audio_directory_is_not_processed(self):
        audio_dir = self.root / "book.wav"
        audio_dir.mkdir()
        processor = batch.BatchProcessor(str(self.model))
        self.assertEqual([], processor.validate_files([str(audio_dir)]))
        self.assertEqual("Audio file not found", processor.results["skipped"][0]["reason"])

    def test_mixed_batch_refuses_invalid_inputs_but_accepts_verified_resume_skips(self):
        good=self.root/'good.wav';good.touch()
        save_receipt=batch.save_batch_receipt
        for second,kind in enumerate(('missing','unsupported','completed')):
            with self.subTest(kind=kind):
                receipt_dir=self.root/kind
                receipt_dir.mkdir()
                other=self.root/('unsupported.txt' if kind=='unsupported' else kind+'.wav')
                if kind!='missing':other.touch()
                if kind=='completed':
                    output=other.with_suffix('.zip')
                    with zipfile.ZipFile(output,'w') as archive:
                        archive.writestr('metadata.jsonl','{"audio_filepath":"train/clip.wav"}\n')
                        archive.writestr('train/clip.wav',b'RIFF-sample')
                    save_receipt(str(output)+'.complete.json',{
                        'source':batch.get_source_identity(str(other)),'volumes':[str(output)]})
                processor=batch.BatchProcessor(str(self.model))
                def worker(path,*args):
                    processor.results['succeeded'].append({'file':path,'output':'fixture.zip',
                        'output_size_mb':0.1,'time':'0s','time_seconds':0})
                with patch.object(batch,'log_gpu_stats'), \
                     patch.object(batch,'get_output_name',side_effect=lambda path:str(Path(path).with_suffix('.zip'))), \
                     patch.object(processor,'ensure_disk_space',return_value=True), \
                     patch.object(processor,'process_file',side_effect=worker) as process, \
                     patch.object(batch,'datetime') as clock, \
                     patch.object(batch,'save_batch_receipt',side_effect=lambda name,data:save_receipt(receipt_dir/name,data)):
                    clock.now.return_value=datetime(2026,10,13,12,0,second)
                    result=processor.run([str(good),str(other)])
                self.assertEqual(kind=='completed',result)
                process.assert_called_once_with(str(good),1,1)
                self.assertEqual([],processor.results['failed'])
                self.assertEqual(1,len(processor.results['skipped']))
                receipts=list(receipt_dir.glob('batch_results_*.json'))
                self.assertEqual(1,len(receipts))
                self.assertEqual(f'batch_results_20261013_1200{second:02d}.json',receipts[0].name)
                receipt=json.loads(receipts[0].read_text())
                self.assertEqual(processor.results,receipt['results'])

    def test_folder_discovery_ignores_audio_named_directory(self):
        audio_dir = self.root / "book.wav"
        audio_dir.mkdir()
        argv = ["batch", "--folder", str(self.root), "--model", str(self.model)]
        with patch.object(sys, "argv", argv), self.assertRaises(SystemExit) as caught:
            batch.main()
        self.assertEqual(1, caught.exception.code)

    def test_invalid_numeric_arguments_stop_before_processing(self):
        audio = self.root / "book.wav"
        audio.touch()
        for option, value in (("--chunk-size", "0"), ("--chunk-size", "nan"),
                              ("--source-threshold", "nan"),
                              ("--source-threshold", "1.1")):
            with self.subTest(option=option, value=value):
                argv = ["batch", str(audio), "--model", str(self.model), option, value]
                with patch.object(sys, "argv", argv), self.assertRaises(SystemExit) as caught:
                    batch.main()
                self.assertEqual(2, caught.exception.code)

    def test_batch_main_holds_gpu_lease_through_run(self):
        from experiments.gpu_guard import acquire_gpu_lock, gpu_is_busy
        audio = self.root / 'book.wav'
        audio.touch()
        lock = str(self.root / 'gpu.lock')
        observed = []
        def run(_processor, _files):
            observed.append(gpu_is_busy(lock))
            return True
        argv = ['batch', str(audio), '--model', str(self.model)]
        with patch.object(sys, 'argv', argv), \
             patch.object(batch, 'acquire_gpu_lock', side_effect=lambda: acquire_gpu_lock(lock)), \
             patch.object(batch.BatchProcessor, 'run', run):
            with self.assertRaises(SystemExit) as result:
                batch.main()
        self.assertEqual(0, result.exception.code)
        self.assertEqual([True], observed)
        self.assertFalse(gpu_is_busy(lock))

    def test_source_directory_is_rejected(self):
        audio = self.root / "book.wav"
        audio.touch()
        argv = ["batch", str(audio), "--model", str(self.model), "--source", str(self.root)]
        with patch.object(sys, "argv", argv), self.assertRaises(SystemExit) as caught:
            batch.main()
        self.assertEqual(2, caught.exception.code)

    def test_fuzzy_source_tie_requires_explicit_choice(self):
        sources = self.root / "sources"
        sources.mkdir()
        (sources / "zeta book.epub").touch()
        (sources / "alpha book.epub").touch()
        # Both candidates overlap one of the two audio tokens equally.
        with self.assertRaisesRegex(ValueError, "Ambiguous"):
            batch._find_source_for("alpha zeta.wav", str(sources))
        candidates = batch.get_source_candidates(str(sources))
        for order in (candidates, list(reversed(candidates))):
            report = batch.get_source_match_report("alpha zeta.wav", str(sources), source_candidates=order)
            self.assertTrue(report['ambiguous'])
            self.assertEqual([str(sources / 'alpha book.epub'), str(sources / 'zeta book.epub')],
                [report['source']] + [row['source'] for row in report['alternatives']])

    def test_source_catalog_is_scanned_once_and_match_reused(self):
        sources = self.root / "sources"
        sources.mkdir()
        audio_files = []
        for name in ("alpha", "beta"):
            (sources / f"{name}.epub").touch()
            audio = self.root / f"{name}.wav"
            audio.touch()
            audio_files.append(str(audio))
        processor = batch.BatchProcessor(str(self.model), source_folder=str(sources))
        original_scandir = os.scandir
        scans = []

        def record_scan(path):
            if str(path) == str(sources):
                scans.append(path)
            return original_scandir(path)

        with patch.object(batch.sys, 'stdin', io.StringIO()), \
             patch.object(batch.os, "scandir", side_effect=record_scan), \
             patch.object(batch, "start_owned_subprocess", side_effect=OSError("stop")) as popen:
            self.assertEqual(audio_files, processor.validate_files(audio_files))
            processor.process_file(audio_files[0], 1, 2)
        self.assertEqual(1, len(scans))
        cmd = popen.call_args.args[0]
        self.assertEqual(str(sources / "alpha.epub"), cmd[cmd.index("--source") + 1])

    def test_preparer_path_does_not_depend_on_current_directory(self):
        audio = self.root / "book.wav"
        audio.touch()
        processor = batch.BatchProcessor(str(self.model))
        with patch.object(batch, "start_owned_subprocess", side_effect=OSError("stop")) as popen:
            processor.process_file(str(audio), 1, 1)
        cmd = popen.call_args.args[0]
        self.assertEqual(str(Path(batch.__file__).resolve().with_name(
            "alexandria_preparer_rocm_compatible.py")), cmd[2])
        self.assertTrue(Path(cmd[2]).is_file())

    def test_unresponsive_child_is_reaped_after_interrupt(self):
        audio = self.root / "book.wav"
        audio.touch()
        processor = batch.BatchProcessor(str(self.model))

        class InterruptedOutput:
            def close(self):
                pass
            def __iter__(self):
                raise KeyboardInterrupt

        class Child:
            pid = 99999999
            stdout = InterruptedOutput()
            def __init__(self):
                self.wait_calls = []
                self.killed = False
            def poll(self):
                return None
            def terminate(self):
                pass
            def wait(self, timeout=None):
                self.wait_calls.append(timeout)
                if timeout is not None:
                    raise batch.subprocess.TimeoutExpired("preparer", timeout)
            def kill(self):
                self.killed = True

        child = Child()
        with patch.object(batch, "start_owned_subprocess", return_value=child):
            with self.assertRaises(KeyboardInterrupt):
                processor.process_file(str(audio), 1, 1)
        self.assertTrue(child.killed)
        self.assertEqual([10, None], child.wait_calls)

    def test_thread_start_failure_stops_worker_and_retains_process_group(self):
        from types import SimpleNamespace
        audio = self.root / "book.wav"
        audio.touch()
        child = SimpleNamespace(pid=99999999, stdout=io.StringIO(""), poll=lambda: None)
        processor = batch.BatchProcessor(str(self.model))
        with patch.object(batch, "start_owned_subprocess", return_value=child), \
                patch.object(batch, "stop_owned_subprocess") as stop, \
                patch.object(batch.threading.Thread, "start", side_effect=RuntimeError("fixture thread start")), \
                patch.object(batch.threading.Thread, "join") as join:
            processor.process_file(str(audio), 1, 1)
        if os.name == "posix":
            self.assertEqual(child.pid, child._alexandria_pgid)
        self.assertGreaterEqual(stop.call_count, 1)
        for call in stop.call_args_list:
            self.assertIs(child, call.args[0])
            self.assertTrue(call.kwargs["force_after_grace"])
        join.assert_not_called()
        self.assertTrue(child.stdout.closed)
        self.assertEqual("fixture thread start", processor.results["failed"][0]["reason"])

    def test_receipt_write_failure_keeps_previous_receipt(self):
        receipt = self.root / "batch_results.json"
        receipt.write_text('{"previous": true}', encoding="utf-8")
        with patch.object(batch.json, "dump", side_effect=OSError("disk full")):
            with self.assertRaises(OSError):
                batch.save_batch_receipt(str(receipt), {"replacement": True})
        self.assertEqual('{"previous": true}', receipt.read_text(encoding="utf-8"))
        self.assertEqual([], list(self.root.glob(".batch_results_*")))

    def test_batch_summary_writes_a_complete_final_receipt(self):
        processor = batch.BatchProcessor(str(self.model))
        processor.results["skipped"].append({"file": "book.wav", "reason": "Already processed"})
        previous_directory = os.getcwd()
        try:
            os.chdir(self.root)
            with patch.object(batch, "log_gpu_stats"):
                processor.print_summary()
            receipts = list(self.root.glob("batch_results_*.json"))
            self.assertEqual(1, len(receipts))
            document = json.loads(receipts[0].read_text())
            self.assertEqual(processor.results, document["results"])
            self.assertEqual(processor.total_time, document["total_time_seconds"])
            self.assertEqual([], list(self.root.glob(".batch_results_*")))
        finally:
            os.chdir(previous_directory)

    def test_same_stem_inputs_have_distinct_stable_output_names(self):
        first = self.root / "first" / "book.wav"
        second = self.root / "second" / "book.mp3"
        first.parent.mkdir()
        second.parent.mkdir()
        self.assertNotEqual(batch.get_output_name(first), batch.get_output_name(second))
        self.assertEqual(batch.get_output_name(first), batch.get_output_name(str(first)))

    def test_invalid_zip_is_reprocessed_but_complete_zip_is_skipped(self):
        audio = self.root / "book.wav"
        audio.touch()
        output = self.root / "dataset.zip"
        processor = batch.BatchProcessor(str(self.model))
        with patch.object(batch, "get_output_name", return_value=str(output)):
            output.write_bytes(b"")
            self.assertEqual([str(audio)], processor.validate_files([str(audio)]))
            output.write_bytes(b"broken zip")
            self.assertEqual([str(audio)], processor.validate_files([str(audio)]))
            with zipfile.ZipFile(output, "w") as archive:
                archive.writestr("metadata.jsonl", '{"audio_filepath":"train/clip.wav"}\n')
                archive.writestr("train/clip.wav", b"RIFF-sample")
            self.assertEqual([str(audio)], processor.validate_files([str(audio)]))
            batch.save_batch_receipt(str(output) + ".complete.json", {
                "source": batch.get_source_identity(str(audio)), "volumes": [str(output)]})
            self.assertEqual([], processor.validate_files([str(audio)]))
            output.write_bytes(b"broken after completion")
            self.assertEqual([str(audio)], processor.validate_files([str(audio)]))
        self.assertEqual("Already processed (use --force to reprocess)",
                         processor.results["skipped"][-1]["reason"])

    def make_audio_completion(self):
        audio = self.root / 'synthetic.wav'
        self.write_synthetic_wav(audio, 1)
        output = self.root / 'dataset.zip'
        with zipfile.ZipFile(output, 'w') as archive:
            archive.writestr('metadata.jsonl', '{"audio_filepath":"train/clip.wav"}\n')
            archive.writestr('train/clip.wav', audio.read_bytes())
        identity = batch.get_source_identity(audio)
        self.assertEqual([str(output)], batch.ensure_completed_volume_receipt(
            str(audio), str(output), {}, identity, None, None))
        return audio, output, identity

    def write_synthetic_wav(self, path, sample):
        with wave.open(str(path), 'wb') as audio:
            audio.setnchannels(1)
            audio.setsampwidth(2)
            audio.setframerate(16000)
            audio.writeframes(sample.to_bytes(2, 'little') * 1600)

    def test_same_metadata_audio_replacement_invalidates_real_resume(self):
        audio, output, _ = self.make_audio_completion()
        processor = batch.BatchProcessor(str(self.model))
        with patch.object(batch, 'get_output_name', return_value=str(output)):
            self.assertEqual([], processor.validate_files([str(audio)]))
            before, stat = audio.read_bytes(), audio.stat()
            self.write_synthetic_wav(audio, 2)
            os.utime(audio, ns=(stat.st_atime_ns, stat.st_mtime_ns))
            self.assertNotEqual(before, audio.read_bytes())
            self.assertEqual(stat.st_size, audio.stat().st_size)
            self.assertEqual(stat.st_mtime_ns, audio.stat().st_mtime_ns)
            with wave.open(str(audio), 'rb') as replacement:
                self.assertEqual(1600, replacement.getnframes())
            self.assertEqual([str(audio)], processor.validate_files([str(audio)]))
        self.assertTrue(batch.is_complete_dataset_zip(str(output)))

    def test_legacy_audio_receipt_reprocesses_without_removing_outputs(self):
        audio, output, identity = self.make_audio_completion()
        marker = Path(str(output) + '.complete.json')
        identity.pop('sha256')
        batch.save_batch_receipt(str(marker), {'source': identity, 'volumes': [str(output)]})
        previous = output.read_bytes(), marker.read_bytes()
        processor = batch.BatchProcessor(str(self.model))
        with patch.object(batch, 'get_output_name', return_value=str(output)):
            self.assertEqual([str(audio)], processor.validate_files([str(audio)]))
        self.assertEqual(previous, (output.read_bytes(), marker.read_bytes()))

    def test_force_bypasses_valid_completion(self):
        audio, output, _ = self.make_audio_completion()
        processor = batch.BatchProcessor(str(self.model), force=True)
        with patch.object(batch, 'get_output_name', return_value=str(output)), \
                patch.object(batch, 'get_completed_volumes') as reader:
            self.assertEqual([str(audio)], processor.validate_files([str(audio)]))
        reader.assert_not_called()

    def test_audio_change_before_publication_preserves_zip_without_receipt(self):
        audio, output, identity = self.make_audio_completion()
        marker = Path(str(output) + '.complete.json')
        marker.unlink()
        previous, stat = output.read_bytes(), audio.stat()
        self.write_synthetic_wav(audio, 2)
        os.utime(audio, ns=(stat.st_atime_ns, stat.st_mtime_ns))
        self.assertEqual([], batch.ensure_completed_volume_receipt(
            str(audio), str(output), {}, identity, None, None))
        self.assertFalse(marker.exists())
        self.assertEqual(previous, output.read_bytes())

    def test_missing_or_unreadable_audio_cannot_resume(self):
        audio, output, _ = self.make_audio_completion()
        def read_source(path, *args, **kwargs):
            if Path(path) == audio:
                raise PermissionError('synthetic denial')
            return open(path, *args, **kwargs)
        with patch.object(batch, 'open', side_effect=read_source):
            self.assertEqual([], batch.get_completed_volumes(str(audio), str(output)))
            with self.assertRaises(PermissionError):
                batch.get_source_identity(audio)
        audio.unlink()
        self.assertEqual([], batch.get_completed_volumes(str(audio), str(output)))
        with self.assertRaises(FileNotFoundError):
            batch.get_source_identity(audio)

    def test_text_identity_uses_one_streamed_content_read(self):
        source = self.root / 'source.txt'
        source.write_text('synthetic text', encoding='utf-8')
        identity = batch.get_source_identity(source)
        with patch.object(batch, 'open', wraps=open) as opened:
            self.assertEqual(identity, batch.get_text_source_identity(source))
        opened.assert_called_once_with(source, 'rb')
        self.assertIsNone(batch.get_text_source_identity(None))
        with patch.object(batch, '_get_source_metadata', side_effect=[
                identity, {**identity, 'mtime_ns': identity['mtime_ns'] + 1}]):
            with self.assertRaisesRegex(ValueError, 'changed while hashing'):
                batch.get_source_identity(source)

    def test_source_guided_completion_rejects_changed_text_even_with_same_stat(self):
        audio=self.root/'book.wav';audio.touch()
        source=self.root/'book.txt';source.write_text('old synthetic source')
        output=self.root/'dataset.zip'
        class Child:
            pid = 99999999
            returncode=0
            def __init__(self): self.stdout=io.StringIO('')
            def poll(self):return 0
            def wait(self):return 0
        def publish(*args,**kwargs):
            with zipfile.ZipFile(output,'w') as archive:
                archive.writestr('metadata.jsonl','{"audio_filepath":"train/clip.wav"}\n')
                archive.writestr('train/clip.wav',b'RIFF-sample')
            return Child()
        for folder in (False,True):
            with self.subTest(folder=folder):
                source.write_text('old synthetic source')
                settings={'source_folder':str(self.root)} if folder else {'source_path':str(source)}
                processor=batch.BatchProcessor(str(self.model),**settings)
                with patch.object(batch,'get_output_name',return_value=str(output)), \
                     patch.object(batch,'start_owned_subprocess',side_effect=publish),patch.object(sys.stdin,'isatty',return_value=False):
                    processor.process_file(str(audio),1,1)
                    self.assertEqual([],processor.validate_files([str(audio)]))
                    stat=source.stat();source.write_text('new synthetic source')
                    os.utime(source,ns=(stat.st_atime_ns,stat.st_mtime_ns))
                    self.assertEqual([str(audio)],processor.validate_files([str(audio)]))
                    source.write_text('old synthetic source')
                    os.utime(source,ns=(stat.st_atime_ns,stat.st_mtime_ns))
                    self.assertEqual([],processor.validate_files([str(audio)]))
                    replacement=self.root/'other-sources'/'book.txt' if folder else source.with_name('other-source.txt')
                    replacement.parent.mkdir(exist_ok=True)
                    source.replace(replacement)
                    if folder:processor.source_folder=str(replacement.parent)
                    else:processor.source_path=str(replacement)
                    self.assertEqual([str(audio)],processor.validate_files([str(audio)]))
                    replacement.replace(source)
                    if folder:
                        with self.assertRaisesRegex(ValueError,'No source match'):
                            processor.validate_files([str(audio)])
                    else:
                        self.assertEqual([str(audio)],processor.validate_files([str(audio)]))
                        with patch.object(batch,'start_owned_subprocess') as child:
                            processor.process_file(str(audio),1,1)
                        child.assert_not_called()
                        self.assertFalse(Path(str(output)+'.complete.json').exists())

    def test_changed_text_during_worker_cannot_publish_completion_receipt(self):
        audio=self.root/'book.wav';audio.touch()
        source=self.root/'book.txt';source.write_text('before')
        output=self.root/'dataset.zip'
        processor=batch.BatchProcessor(str(self.model),source_path=str(source))
        class Child:
            pid = 99999999
            returncode=0
            def __init__(self): self.stdout=io.StringIO('')
            def poll(self):return 0
            def wait(self):return 0
        def publish(*args,**kwargs):
            with zipfile.ZipFile(output,'w') as archive:
                archive.writestr('metadata.jsonl','{"audio_filepath":"train/clip.wav"}\n')
                archive.writestr('train/clip.wav',b'RIFF-sample')
            original=source.stat();source.write_text('after!')
            os.utime(source,ns=(original.st_atime_ns,original.st_mtime_ns))
            return Child()
        with patch.object(batch,'get_output_name',return_value=str(output)), \
             patch.object(batch,'start_owned_subprocess',side_effect=publish):
            processor.process_file(str(audio),1,1)
        self.assertFalse(Path(str(output)+'.complete.json').exists())
        self.assertEqual([],processor.results['succeeded'])
        self.assertEqual(1,len(processor.results['failed']))
        self.assertTrue(output.is_file())

    def test_multivolume_success_is_recorded_and_source_change_reprocesses(self):
        audio = self.root / "book.wav"
        audio.touch()
        output = self.root / "dataset.zip"
        volume = self.root / "dataset_Speaker_vol01.zip"
        processor = batch.BatchProcessor(str(self.model))

        class Child:
            pid = 99999999
            stdout = io.StringIO('')
            returncode = 0
            def poll(self):
                return 0
            def wait(self):
                return 0

        def write_volume(*args, **kwargs):
            with zipfile.ZipFile(volume, "w") as archive:
                archive.writestr("metadata.jsonl", '{"audio_filepath":"train/clip.wav"}\n')
                archive.writestr("train/clip.wav", b"RIFF-sample")
            return Child()

        with patch.object(batch, "get_output_name", return_value=str(output)), \
             patch.object(batch, "start_owned_subprocess", side_effect=write_volume):
            processor.process_file(str(audio), 1, 1)
            self.assertEqual([str(volume)], processor.results["succeeded"][0]["outputs"])
            self.assertEqual([], processor.validate_files([str(audio)]))
            stat = audio.stat()
            os.utime(audio, ns=(stat.st_atime_ns, stat.st_mtime_ns + 1_000_000_000))
            self.assertEqual([str(audio)], processor.validate_files([str(audio)]))

    def test_eta_uses_only_the_matching_successful_time_population(self):
        audio = self.root / "book.wav"
        audio.touch()
        for successful_times, failed_time in (([20, 40], 80), ([20], 0), ([], 80)):
            with self.subTest(successful_times=successful_times, failed_time=failed_time):
                processor = batch.BatchProcessor(str(self.model), skip_disk_check=True)
                processor.results["succeeded"] = [{"time_seconds": value} for value in successful_times]
                processor.results["failed"] = [{"time": "failure"}] if failed_time else []
                processor.total_time = sum(successful_times) + failed_time
                with patch.object(processor, "ensure_disk_space", return_value=True), \
                     patch.object(batch, "get_output_name", side_effect=RuntimeError("stop after ETA")), \
                     patch.object(batch.logger, "info") as log:
                    with self.assertRaisesRegex(RuntimeError, "stop after ETA"):
                        processor.process_file(str(audio), 3, 5)
                lines = [call.args[0] for call in log.call_args_list if "Batch ETA:" in call.args[0]]
                self.assertEqual(1, len(lines))
                if successful_times:
                    expected = sum(successful_times) / len(successful_times) * 3
                    self.assertIn("~" + batch.format_duration(expected), lines[0])
                    self.assertIn("3 files remaining", lines[0])
                else:
                    self.assertIn("calculating after first file completes", lines[0])

    def test_validation_oserror_fails_only_that_file_and_batch_continues(self):
        first, second = self.root / "first.wav", self.root / "second.wav"
        first.touch()
        second.touch()
        processor = batch.BatchProcessor(str(self.model), force=True)
        original = batch.get_output_volumes
        def lookup(path):
            if "first" in path:
                raise OSError("permission denied")
            return original(path)
        processed = []
        def worker(path, index, total):
            processed.append(path)
            processor.results["succeeded"].append({
                "file": path, "output": "fixture.zip", "output_size_mb": 0,
                "time": "0s", "time_seconds": 0})
        with patch.object(batch, "get_output_volumes", side_effect=lookup), \
                patch.object(batch, "log_gpu_stats"), \
                patch.object(batch, "save_batch_receipt"), \
                patch.object(processor, "ensure_disk_space", return_value=True), \
                patch.object(processor, "process_file", side_effect=worker):
            result = processor.run([str(first), str(second)])
        self.assertEqual([str(second)], processed)
        self.assertFalse(result)
        self.assertEqual(1, len(processor.results["failed"]))
        self.assertEqual({"file": str(first), "reason": "permission denied"},
                         processor.results["failed"][0])

    def test_batch_progress_excludes_files_that_failed_validation(self):
        paths = [self.root / name for name in ("first.wav", "second.wav", "third.wav")]
        for path in paths:
            path.touch()
        processor = batch.BatchProcessor(str(self.model), force=True)
        original = batch.get_output_volumes
        def lookup(path):
            if "first" in path:
                raise OSError("permission denied")
            return original(path)
        def worker(path, index, total):
            processor.results["succeeded"].append({
                "file": path, "output": "fixture.zip", "output_size_mb": 0,
                "time": "0s", "time_seconds": 0})
        with patch.object(batch, "get_output_volumes", side_effect=lookup), \
                patch.object(batch, "log_gpu_stats"), patch.object(batch.time, "sleep"), \
                patch.object(batch, "save_batch_receipt"), \
                patch.object(processor, "ensure_disk_space", return_value=True), \
                patch.object(processor, "process_file", side_effect=worker), \
                self.assertLogs(batch.logger, "INFO") as logs:
            processor.run([str(path) for path in paths])
        progress = [line for line in logs.output if "Batch progress" in line]
        self.assertEqual(2, len(progress))
        self.assertIn("1/2 files (50.0%)", progress[0])
        self.assertIn("2/2 files (100.0%)", progress[1])

    def test_all_files_failing_validation_return_failure_without_dispatch(self):
        first, second = self.root / "first.wav", self.root / "second.wav"
        first.touch()
        second.touch()
        processor = batch.BatchProcessor(str(self.model), force=True)
        with patch.object(batch, "get_output_volumes", side_effect=OSError("unreadable output")), \
                patch.object(batch, "log_gpu_stats"), \
                patch.object(processor, "process_file") as process:
            result = processor.run([str(first), str(second)])
        self.assertFalse(result)
        process.assert_not_called()
        self.assertEqual([{"file": str(first), "reason": "unreadable output"},
                          {"file": str(second), "reason": "unreadable output"}],
                         processor.results["failed"])

    def test_process_file_stat_oserror_records_failure_without_aborting(self):
        audio = self.root / "book.wav"
        audio.touch()
        processor = batch.BatchProcessor(str(self.model), skip_disk_check=True)
        with patch.object(batch, "get_volume_state", side_effect=OSError("stale volume")):
            processor.process_file(str(audio), 1, 1)
        self.assertEqual([], processor.results["succeeded"])
        self.assertEqual([{"file": str(audio), "reason": "stale volume"}],
                         processor.results["failed"])

    def test_process_file_oserror_does_not_stop_the_next_file(self):
        first, second = self.root / "first.wav", self.root / "second.wav"
        first.touch()
        second.touch()
        processor = batch.BatchProcessor(str(self.model), skip_disk_check=True, force=True)
        with patch.object(batch, "get_volume_state", side_effect=OSError("stale volume")), \
                patch.object(batch, "log_gpu_stats"), patch.object(batch.time, "sleep"), \
                patch.object(batch, "save_batch_receipt"):
            result = processor.run([str(first), str(second)])
        self.assertFalse(result)
        self.assertEqual([str(first), str(second)],
                         [item["file"] for item in processor.results["failed"]])

    def test_disk_probe_oserror_stays_a_disk_refusal_not_a_file_error(self):
        audio = self.root / "book.wav"
        audio.touch()
        processor = batch.BatchProcessor(str(self.model))
        with patch.object(batch, "get_disk_probe_path", side_effect=OSError("probe failed")), \
                patch.object(batch, "start_owned_subprocess") as launch:
            processor.process_file(str(audio), 1, 1)
        launch.assert_not_called()
        self.assertTrue(processor.disk_refused)
        self.assertEqual(1, len(processor.results["failed"]))
        self.assertEqual(str(audio), processor.results["failed"][0]["file"])
        self.assertIn("Disk space admission refused", processor.results["failed"][0]["reason"])

    def test_failed_rerun_invalidates_previous_completion_marker(self):
        audio = self.root / "book.wav"
        audio.touch()
        output = self.root / "dataset.zip"
        marker = Path(str(output) + ".complete.json")
        batch.save_batch_receipt(str(marker), {
            "source": batch.get_source_identity(str(audio)), "volumes": [str(output)]})
        processor = batch.BatchProcessor(str(self.model), force=True)
        with patch.object(batch, "get_output_name", return_value=str(output)), \
             patch.object(batch, "start_owned_subprocess", side_effect=OSError("launch failed")):
            processor.process_file(str(audio), 1, 1)
        self.assertFalse(marker.exists())
        self.assertEqual("launch failed", processor.results["failed"][0]["reason"])

    def test_batch_resume_flag_handles_new_interrupted_and_different_books(self):
        import alexandria_run_manifest as run_manifest
        from types import SimpleNamespace

        book_a = self.root / "book_a.wav"
        book_b = self.root / "book_b.wav"
        self.write_synthetic_wav(book_a, 1)
        self.write_synthetic_wav(book_b, 2)
        previous_cwd = os.getcwd()
        os.chdir(self.root)
        try:
            work_dir = self.root / "dataset_temp"

            def run_with_real_manifest(processor, audio_path, *, keep_temp=False):
                seen_cmd = []
                out_zip = self.root / f"{audio_path.stem}.zip"

                class Child:
                    pid = 99999999
                    stdout = io.StringIO("")
                    returncode = 0

                    def poll(self):
                        return self.returncode

                    def wait(self):
                        return self.returncode

                def spawn(cmd, **kwargs):
                    seen_cmd.append(list(cmd))
                    child = Child()
                    identity = run_manifest.get_run_identity(SimpleNamespace(
                        audio=str(audio_path), source=None, chunk_size=10.0,
                        phase=None, resume="--resume" in cmd, hf_token=None,
                        output=str(out_zip),
                    ))
                    try:
                        run_manifest.ensure_run_manifest(
                            work_dir, identity, fresh="--resume" not in cmd)
                    except run_manifest.RunStateError as err:
                        child.stdout = io.StringIO(f"error: {err}\n")
                        child.returncode = 2
                        return child
                    if keep_temp:
                        asr = work_dir / "asr_segments.json"
                        asr.write_text('{"detected_lang": "en", "word_segments": []}', encoding="utf-8")
                        run_manifest.mark_artifact_complete(work_dir, identity, "asr", asr)
                        child.returncode = 1
                        return child
                    with zipfile.ZipFile(out_zip, "w") as archive:
                        archive.writestr("metadata.jsonl", '{"audio_filepath":"train/clip.wav"}\n')
                        archive.writestr("train/clip.wav", b"RIFF-sample")
                    run_manifest.cleanup_run_artifacts(work_dir, identity)
                    return child

                with patch.object(batch, "get_output_name", return_value=str(out_zip)), \
                     patch.object(batch, "start_owned_subprocess", side_effect=spawn):
                    processor.process_file(str(audio_path), 1, 1)
                return seen_cmd[0] if seen_cmd else None

            # 1. New book without --force: no manifest exists -> no --resume -> succeeds.
            proc_new = batch.BatchProcessor(str(self.model), skip_disk_check=True)
            cmd_new = run_with_real_manifest(proc_new, book_a)
            self.assertNotIn("--resume", cmd_new)
            self.assertEqual(1, len(proc_new.results["succeeded"]))
            self.assertEqual([], proc_new.results["failed"])

            # 2. Interrupted run of book_a leaves manifest + partial artifact.
            proc_interrupted = batch.BatchProcessor(str(self.model), skip_disk_check=True)
            cmd_int = run_with_real_manifest(proc_interrupted, book_a, keep_temp=True)
            self.assertNotIn("--resume", cmd_int)
            self.assertTrue((work_dir / run_manifest.MANIFEST_NAME).is_file())
            self.assertTrue((work_dir / "asr_segments.json").is_file())

            # 3. Different book (book_b) after interrupted book_a without --force:
            #    book_a's work is kept in its own folder, and book_b is made.
            before = (work_dir / "asr_segments.json").read_bytes()
            kept = Path(batch.get_kept_work_dir(str(work_dir), str(book_a.resolve())))
            proc_other = batch.BatchProcessor(str(self.model), skip_disk_check=True)
            self.assertNotIn("--resume", run_with_real_manifest(proc_other, book_b))
            self.assertEqual(1, len(proc_other.results["succeeded"]))
            self.assertEqual(before, (kept / "asr_segments.json").read_bytes())

            # 4. Resuming the interrupted book_a without --force: passes --resume -> succeeds.
            proc_resume = batch.BatchProcessor(str(self.model), skip_disk_check=True)
            cmd_resume = run_with_real_manifest(proc_resume, Path("book_a.wav"))  # also with a relative path
            self.assertIn("--resume", cmd_resume)
            self.assertEqual(1, len(proc_resume.results["succeeded"]))
            self.assertEqual([], proc_resume.results["failed"])

            self.assertFalse(kept.exists())

            #    A book that fails for good after its transcription never stops another
            #    one, in this run or the next, and its work stays.
            for _run in range(2):
                run_with_real_manifest(batch.BatchProcessor(str(self.model), skip_disk_check=True),
                                       book_a, keep_temp=True)
                proc_after_bad = batch.BatchProcessor(str(self.model), skip_disk_check=True)
                self.assertNotIn("--resume", run_with_real_manifest(proc_after_bad, book_b))
                self.assertEqual(1, len(proc_after_bad.results["succeeded"]))
                self.assertEqual(before, (kept / "asr_segments.json").read_bytes())
            batch.ensure_own_work_restored(str(work_dir), str(book_a.resolve()))

            #    It is refused, and nothing moves, while another run owns the folder, when the
            #    folder is a link, or when the kept folder already holds work.
            def refuse_book_b(message):
                proc_refused = batch.BatchProcessor(str(self.model), skip_disk_check=True)
                self.assertIsNone(run_with_real_manifest(proc_refused, book_b))
                self.assertIn(message, proc_refused.results["failed"][0]["reason"])
                self.assertIn("book_a.wav", proc_refused.results["failed"][0]["reason"])
                self.assertEqual(before, (work_dir / "asr_segments.json").read_bytes())

            with patch.object(batch, "acquire_run_lock", side_effect=run_manifest.RunStateError("Another run")):
                refuse_book_b("Another run")
            with patch.object(batch, "is_link_or_junction", return_value=True):
                refuse_book_b("is a link")
            kept.mkdir()
            (kept / "metadata.jsonl").write_text("{}\n", encoding="utf-8")
            refuse_book_b("holds work too")
            self.assertTrue((kept / "metadata.jsonl").is_file())
            (kept / "metadata.jsonl").unlink()
            kept.rmdir()

            # 5. Interrupted book_a followed by book_b WITH --force: logs warning before discarding.
            run_with_real_manifest(
                batch.BatchProcessor(str(self.model), skip_disk_check=True),
                book_a, keep_temp=True,
            )
            proc_force = batch.BatchProcessor(str(self.model), force=True, skip_disk_check=True)
            with self.assertLogs(batch.logger, "WARNING") as logs:
                cmd_force = run_with_real_manifest(proc_force, book_b)
            self.assertNotIn("--resume", cmd_force)
            self.assertEqual(1, len(proc_force.results["succeeded"]))
            joined_logs = "\n".join(logs.output)
            self.assertIn("unfinished work", joined_logs)
            self.assertIn("book_a.wav", joined_logs)

            # 6. A run that stopped before it had any work (a file that can't be
            #    read) leaves only its manifest. It must not block the next book.
            run_manifest.ensure_run_manifest(work_dir, {"audio": {"path": str(book_a)}}, fresh=True)
            proc_next = batch.BatchProcessor(str(self.model), skip_disk_check=True)
            self.assertNotIn("--resume", run_with_real_manifest(proc_next, book_b))
            self.assertEqual(1, len(proc_next.results["succeeded"]))

            # 7. Clips, metadata, or finished ASR without a manifest (runs from
            #    before #707) or with a damaged/odd manifest are never deleted without --force.
            for manifest in (None, "", '{"identity": "x", "artifacts": {}}'):
                for work_file in ("metadata.jsonl", "sample_00000.wav", "asr_segments.json", "enriched_segments.json"):
                    with self.subTest(manifest=manifest, work_file=work_file):
                        if work_dir.exists():
                            for child in work_dir.iterdir():
                                child.unlink()
                        work_dir.mkdir(exist_ok=True)
                        (work_dir / work_file).write_text("{}\n", encoding="utf-8")
                        if manifest is not None:
                            (work_dir / run_manifest.MANIFEST_NAME).write_text(manifest, encoding="utf-8")
                        proc_old = batch.BatchProcessor(str(self.model), skip_disk_check=True)
                        self.assertIsNone(run_with_real_manifest(proc_old, book_b))
                        self.assertEqual(1, len(proc_old.results["failed"]))
                        self.assertTrue((work_dir / work_file).is_file())

            #    A folder that can't be listed may hold work.
            with patch.object(batch.os, "scandir", side_effect=PermissionError("denied")):
                self.assertTrue(batch.get_unfinished_work(work_dir)[0])

            # 8. An odd or damaged manifest with no clips, metadata, or finished
            #    ASR must not block the next good book without --force.
            for odd_manifest in (
                '{"identity": "x", "artifacts": {}}',
                '{"identity": {"audio": {"path": "/tmp/a.wav"}}, "artifacts": "asr"}',
                '{"identity": {"audio"',
            ):
                with self.subTest(odd_manifest=odd_manifest):
                    if work_dir.exists():
                        for child in work_dir.iterdir():
                            child.unlink()
                    work_dir.mkdir(exist_ok=True)
                    (work_dir / run_manifest.MANIFEST_NAME).write_text(odd_manifest, encoding="utf-8")
                    proc_after_odd = batch.BatchProcessor(str(self.model), skip_disk_check=True)
                    self.assertNotIn("--resume", run_with_real_manifest(proc_after_odd, book_b))
                    self.assertEqual(1, len(proc_after_odd.results["succeeded"]))
        finally:
            os.chdir(previous_cwd)


if __name__ == "__main__":
    unittest.main()
