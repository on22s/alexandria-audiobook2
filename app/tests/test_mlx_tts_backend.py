"""MLX backend (#1442) with a stand-in worker: protocol, ownership, cancellation, dispatch.

The fake worker speaks the real protocol from plain Python, so these run on any
CI host. Native MLX behaviour is qualified separately on Apple Silicon.
"""
import contextlib
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import textwrap
import threading
import time
import unittest
from unittest.mock import patch

import file_access
import mlx_tts_backend
from mlx_tts_backend import (DEFAULT_MLX_MODELS, MLXGenerationCancelled, MLXWorkerClient,
                             get_mlx_backend_status, get_mlx_settings)
import tts

FAKE_WORKER = textwrap.dedent('''
    import json, math, os, struct, sys, time, wave
    for line in sys.stdin:
        request = json.loads(line)
        if request.get("op") == "status":
            print(json.dumps({"id": request["id"], "ok": True, "pid": os.getpid()}), flush=True)
            continue
        text = request.get("text", "")
        if "DIE" in text:
            os._exit(3)
        if "FAIL" in text:
            print(json.dumps({"id": request["id"], "ok": False, "type": "ValueError", "error": "bad input"}), flush=True)
            continue
        if "SLOW" in text:
            time.sleep(60)
        if request.get("family") == "lora":
            # Proves the engine still holds the private snapshot while the worker reads it.
            request["adapter_files_at_request"] = sorted(os.listdir(request["adapter_path"]))
        with open(request["output"] + ".request.json", "w") as record:
            json.dump(request, record)
        partial = request["output"] + ".partial"
        with wave.open(partial, "wb") as out:
            out.setnchannels(1); out.setsampwidth(2); out.setframerate(24000)
            out.writeframes(b"".join(struct.pack("<h", int(9000 * math.sin(i / 8))) for i in range(36000)))
        os.replace(partial, request["output"])
        reply = {"id": request["id"], "ok": True, "sample_rate": 24000, "samples": 36000, "pid": os.getpid()}
        if request.get("family") == "clone":
            reply["reference_cache"] = {"prepared_audio": {"hits": 1, "misses": 1},
                                        "reference_codes": {"hits": 0, "misses": 2}}
        print(json.dumps(reply), flush=True)
''')


class MLXTestBase(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.worker = self.root / 'fake_worker.py'
        self.worker.write_text(FAKE_WORKER)
        self.client = MLXWorkerClient(sys.executable, worker=self.worker)

    def tearDown(self):
        self.client.ensure_stopped_if_idle()
        self.tmp.cleanup()

    def request(self, text, **extra):
        output = self.root / f'out-{time.monotonic_ns()}.wav'
        return output, dict({'op': 'generate', 'text': text, 'output': str(output)}, **extra)


class MLXWorkerClientTests(MLXTestBase):
    def test_round_trip_reuses_one_worker_and_publishes_whole_files(self):
        first, payload = self.request('Hello there.')
        reply = self.client.request(payload)
        second, payload = self.request('Again.')
        again = self.client.request(payload)
        self.assertEqual(24000, reply['sample_rate'])
        self.assertTrue(first.exists() and second.exists())
        self.assertEqual(reply['pid'], again['pid'])

    def test_cancel_mid_request_stops_the_worker_and_publishes_nothing(self):
        output, payload = self.request('SLOW line')
        process_holder = {}
        started = time.monotonic()

        def cancel():
            process_holder.setdefault('process', self.client._process)
            return time.monotonic() - started > 0.5
        with self.assertRaises(MLXGenerationCancelled):
            self.client.request(payload, cancel_check=cancel)
        self.assertLess(time.monotonic() - started, 30)
        self.assertIsNone(self.client._process)
        self.assertIsNotNone(process_holder['process'].poll())
        self.assertFalse(output.exists() or Path(f'{output}.partial').exists())

    def test_error_reply_raises_and_keeps_the_worker(self):
        _, payload = self.request('FAIL here')
        with self.assertRaisesRegex(RuntimeError, 'bad input'):
            self.client.request(payload)
        process = self.client._process
        output, payload = self.request('Fine now.')
        self.client.request(payload)
        self.assertIs(process, self.client._process)
        self.assertTrue(output.exists())

    def test_worker_death_is_reported_and_the_next_request_restarts(self):
        _, payload = self.request('DIE now')
        with self.assertRaisesRegex(RuntimeError, 'exited unexpectedly'):
            self.client.request(payload)
        output, payload = self.request('Back again.')
        self.client.request(payload)
        self.assertTrue(output.exists())

    def test_idle_stop_refuses_while_a_request_runs(self):
        _, payload = self.request('SLOW line')
        stop = threading.Event()
        thread = threading.Thread(target=lambda: self.assertRaises(
            MLXGenerationCancelled, self.client.request, payload, cancel_check=stop.is_set))
        thread.start()
        deadline = time.monotonic() + 10
        while self.client._process is None and time.monotonic() < deadline:
            time.sleep(0.05)
        self.assertFalse(self.client.ensure_stopped_if_idle())
        stop.set()
        thread.join(30)
        self.assertFalse(thread.is_alive())
        self.assertTrue(self.client.ensure_stopped_if_idle())
        self.assertIsNone(self.client._process)

    def test_missing_interpreter_fails_before_starting_anything(self):
        client = MLXWorkerClient(str(self.root / 'no' / 'python'), worker=self.worker)
        _, payload = self.request('Hello.')
        with self.assertRaisesRegex(FileNotFoundError, 'MLX environment missing'):
            client.request(payload)
        self.assertIsNone(client._process)


class MLXStatusTests(unittest.TestCase):
    def test_settings_default_and_ignore_unknown_or_blank_models(self):
        settings = get_mlx_settings({'mlx_models': {'custom': '/m/custom', 'lora': '/m/lora', 'clone': ' '}})
        self.assertEqual('/m/custom', settings['models']['custom'])
        self.assertEqual(DEFAULT_MLX_MODELS['clone'], settings['models']['clone'])
        self.assertNotIn('lora', settings['models'])
        self.assertTrue(settings['python'].endswith(os.path.join('mlx_env', 'bin', 'python')))

    def test_status_names_each_missing_piece(self):
        with tempfile.TemporaryDirectory() as tmp:
            settings = {'python': os.path.join(tmp, 'missing-python'),
                        'models': dict(DEFAULT_MLX_MODELS, design=os.path.join(tmp, 'missing-model'))}
            with patch.object(mlx_tts_backend, 'is_mlx_platform', return_value=False):
                status = get_mlx_backend_status(settings)
        self.assertFalse(status['ready'])
        text = ' '.join(status['problems'])
        self.assertIn('Apple Silicon', text)
        self.assertIn('mlx_env', text)
        self.assertIn('design MLX model folder', text)

    def fake_env(self, root, with_mlx_audio):
        python = Path(root) / 'mlx_env' / 'bin' / 'python'
        python.parent.mkdir(parents=True)
        python.write_text('')
        site = Path(root) / 'mlx_env' / 'lib' / 'python3.11' / 'site-packages'
        site.mkdir(parents=True)
        if with_mlx_audio:
            (site / 'mlx_audio').mkdir()
        return str(python)

    def test_status_ready_with_installed_env_and_hub_ids(self):
        with tempfile.TemporaryDirectory() as tmp,              patch.object(mlx_tts_backend, 'is_mlx_platform', return_value=True):
            status = get_mlx_backend_status({'python': self.fake_env(tmp, True), 'models': dict(DEFAULT_MLX_MODELS)})
        self.assertEqual({'ready': True, 'problems': []}, {k: status[k] for k in ('ready', 'problems')})

    def test_status_flags_an_env_whose_package_install_failed(self):
        # The 2026-11-01 fresh install left exactly this: an interpreter and no mlx-audio.
        with tempfile.TemporaryDirectory() as tmp,              patch.object(mlx_tts_backend, 'is_mlx_platform', return_value=True):
            status = get_mlx_backend_status({'python': self.fake_env(tmp, False), 'models': dict(DEFAULT_MLX_MODELS)})
        self.assertFalse(status['ready'])
        self.assertIn('mlx-audio is not installed', ' '.join(status['problems']))

    def test_install_builds_mlx_env_with_python_311_and_replaces_a_wrong_one(self):
        install = Path(__file__).resolve().parents[2] / 'install.js'
        steps = json.loads(subprocess.check_output(
            ['node', '-p', 'JSON.stringify(require(process.argv[1]).run)', str(install)], text=True))
        packages, = [step for step in steps if step.get('params', {}).get('venv') == 'mlx_env']
        index = steps.index(packages)
        remove, create = steps[index - 2:index]
        apple = "platform === 'darwin' && arch === 'arm64'"
        self.assertEqual('fs.rm', remove['method'])
        self.assertEqual('mlx_env', remove['params']['path'])
        self.assertEqual("{{" + apple + " && exists('mlx_env') && !exists('mlx_env/bin/python3.11')}}", remove['when'])
        # Update must also move a working Python 3.11 off the cache, keeping its packages.
        self.assertEqual('{{' + apple + '}}', create['when'])
        self.assertEqual(create['when'], packages['when'])
        self.assertEqual('shell.run', create['method'])
        self.assertEqual({
            'env': {'UV_PYTHON_INSTALL_DIR': '.python', 'UV_PYTHON_PREFERENCE': 'only-managed'},
            'message': 'uv venv --python 3.11 --relocatable --allow-existing mlx_env',
        }, create['params'])
        self.assertNotIn('venv_python', packages['params'])

    def test_mlx_defaults_are_the_local_model_repos_and_install_fetches_only_those(self):
        # One cached copy serves both modes; a second converted copy would be about 10 GB of duplicates.
        local = tts.TTSEngine._LOCAL_MODEL_IDS
        self.assertEqual({family: local[family] for family in DEFAULT_MLX_MODELS}, DEFAULT_MLX_MODELS)
        install = (Path(__file__).parent.parent.parent / 'install.js').read_text(encoding='utf-8')
        step = install[install.index('venv: "mlx_env"'):]
        step = step[:step.index('}, {')]
        self.assertIn('download_model_snapshot as s', step)
        self.assertIn("s('Qwen/Qwen3-TTS-12Hz-1.7B-' + f)", step)
        self.assertNotIn('mlx-community', install)


class MLXEngineDispatchTests(MLXTestBase):
    def engine(self, **tts_config):
        engine = tts.TTSEngine({'tts': dict({'mode': 'mlx', 'language': 'English', 'max_new_tokens': 1024,
                                             'mlx_python': sys.executable}, **tts_config)})
        engine._mlx_client = self.client
        return engine

    def recorded(self, output):
        return json.loads(Path(f'{output}.pending').parent.joinpath(
            next(p.name for p in Path(output).parent.iterdir() if p.name.endswith('.request.json'))).read_text())

    def ready(self):
        # Status has its own tests; here the stand-in interpreter is not an MLX env.
        return patch.object(tts, 'get_mlx_backend_status', return_value={'ready': True, 'problems': []})

    def test_custom_voice_publishes_and_sends_speaker_seed_language_cap(self):
        output = self.root / 'custom' / 'line.wav'
        output.parent.mkdir()
        with self.ready(), contextlib.redirect_stdout(io.StringIO()):
            self.assertTrue(self.engine().generate_custom_voice(
                'A short synthetic line.', '', 'S', {'S': {'voice': 'Ryan', 'seed': 7}}, str(output)))
        sent = self.recorded(output)
        self.assertEqual(('custom', 'Ryan', 7, 'English', 1024),
                         (sent['family'], sent['speaker'], sent['seed'], sent['language'], sent['max_tokens']))
        self.assertEqual(DEFAULT_MLX_MODELS['custom'], sent['model'])
        self.assertTrue(output.exists())
        self.assertEqual(['line.wav'], sorted(p.name for p in output.parent.iterdir() if p.suffix == '.wav'))

    def test_clone_voice_sends_the_resolved_reference(self):
        reference = self.root / 'ref.wav'
        reference.write_bytes(b'RIFF')
        output = self.root / 'clone' / 'line.wav'
        output.parent.mkdir()
        voice = {'C': {'type': 'clone', 'ref_audio': str(reference), 'ref_text': 'Reference words.', 'seed': 3}}
        with self.ready(), contextlib.redirect_stdout(io.StringIO()):
            self.assertTrue(self.engine().generate_clone_voice('A cloned line.', 'C', voice, str(output)))
        sent = self.recorded(output)
        self.assertEqual(('clone', str(reference), 'Reference words.', 3),
                         (sent['family'], sent['ref_audio'], sent['ref_text'], sent['seed']))

    def test_clone_reports_worker_cache_counts_to_diagnostics_and_custom_does_not(self):
        reference = self.root / 'ref.wav'
        reference.write_bytes(b'RIFF')
        (self.root / 'a').mkdir(); (self.root / 'b').mkdir()
        voice = {'C': {'type': 'clone', 'ref_audio': str(reference), 'ref_text': 'Reference words.', 'seed': 3},
                 'S': {'voice': 'Ryan', 'seed': 7}}
        with self.ready(), patch.object(tts, 'record_tts_reference_cache') as record,                 contextlib.redirect_stdout(io.StringIO()):
            engine = self.engine()
            self.assertTrue(engine.generate_custom_voice('A line.', '', 'S', voice, str(self.root / 'a' / 'x.wav')))
            record.assert_not_called()
            self.assertTrue(engine.generate_clone_voice('A cloned line.', 'C', voice, str(self.root / 'b' / 'y.wav')))
        record.assert_called_once_with({'hits': 1, 'misses': 1}, {'hits': 0, 'misses': 2})

    def test_voice_design_returns_path_and_rate(self):
        output = self.root / 'design' / 'preview.wav'
        with self.ready(), contextlib.redirect_stdout(io.StringIO()):
            path, rate = self.engine().generate_voice_design('A calm narrator.', 'Designed words.', seed=5,
                                                             preview_path=str(output))
        self.assertEqual((str(output), 24000), (path, rate))
        sent = self.recorded(output)
        self.assertEqual(('design', 'A calm narrator.', 5), (sent['family'], sent['instruct'], sent['seed']))

    def test_a_designed_preview_is_written_under_a_short_name(self):
        # file_access._LONGEST_DATA_NAME counts on this: the preview is no longer the longest name.
        with self.ready(), contextlib.redirect_stdout(io.StringIO()), \
                patch.object(tts, '_resolve_asset_path', side_effect=lambda path: str(self.root / path)):
            path, _rate = self.engine().generate_voice_design('A calm narrator.', 'Designed words.', seed=5)
        preview, written = (Path(name).relative_to(self.root).as_posix()
                            for name in (path, self.recorded(path)['output']))
        self.assertRegex(preview, r'^designed_voices/previews/preview_[0-9a-f]{32}\.wav$')
        self.assertRegex(written[len(preview):], r'^\.pending\.[0-9a-f]{8}$')
        # The worker writes a second file beside it first.
        self.assertLessEqual(len(written + '.partial'), file_access._LONGEST_DATA_NAME)
        self.assertEqual([Path(path).name], [p.name for p in Path(path).parent.iterdir() if p.suffix == '.wav'])

    def test_lora_is_served_by_mlx_and_ensemble_is_still_refused(self):
        engine = self.engine()
        self.assertEqual('mlx', engine.get_voice_backend('lora'))
        with self.assertRaises(tts.UnsupportedVoiceBackendError):
            engine.get_voice_backend('ensemble')

    def adapter(self, name='voice_a', ref_text='A synthetic reference line.'):
        folder = self.root / 'models' / name
        folder.mkdir(parents=True)
        (folder / 'adapter_config.json').write_text(json.dumps({'r': 2, 'lora_alpha': 4, 'target_modules': ['q_proj']}))
        (folder / 'adapter_model.safetensors').write_bytes(b'weights')
        (folder / 'ref_sample.wav').write_bytes(b'RIFF')
        (folder / 'training_meta.json').write_text(json.dumps({'ref_sample_text': ref_text}))
        return folder

    def test_lora_line_sends_snapshot_generation_style_and_publishes(self):
        folder = self.adapter()
        output = self.root / 'lora' / 'line.wav'
        output.parent.mkdir()
        voice = {'type': 'lora', 'adapter_path': str(folder), 'seed': 9, 'character_style': 'Warm and low.'}
        with self.ready(), contextlib.redirect_stdout(io.StringIO()):
            self.assertTrue(self.engine().generate_lora_voice('A LoRA line.', 'Quietly.', voice, str(output)))
        sent = self.recorded(output)
        self.assertEqual(('lora', 9, 'Quietly. Warm and low.', 'English'),
                         (sent['family'], sent['seed'], sent['instruct'], sent['language']))
        self.assertEqual(tts.get_adapter_generation_sha256(str(folder)), sent['adapter_generation'])
        self.assertNotEqual(str(folder), sent['adapter_path'])  # a private snapshot, not the live folder
        self.assertEqual(os.path.join(sent['adapter_path'], 'ref_sample.wav'), sent['ref_audio'])
        self.assertEqual(['adapter_config.json', 'adapter_model.safetensors', 'ref_sample.wav', 'training_meta.json'],
                         sent['adapter_files_at_request'])
        self.assertFalse(os.path.exists(sent['adapter_path']))  # released after the render
        self.assertEqual(DEFAULT_MLX_MODELS['clone'], sent['model'])
        self.assertTrue(output.exists())

    def test_lora_generation_pin_mismatch_refuses_before_the_worker(self):
        folder = self.adapter()
        output = self.root / 'pin' / 'line.wav'
        output.parent.mkdir()
        voice = {'type': 'lora', 'adapter_path': str(folder), 'seed': 1, 'adapter_generation_sha256': '0' * 64}
        with self.ready(), contextlib.redirect_stdout(io.StringIO()):
            self.assertFalse(self.engine().generate_lora_voice('A line.', '', voice, str(output)))
        self.assertEqual([], list(output.parent.iterdir()))

    def test_lora_without_reference_transcript_refuses(self):
        folder = self.adapter(ref_text='  ')
        output = self.root / 'meta' / 'line.wav'
        output.parent.mkdir()
        with self.ready(), contextlib.redirect_stdout(io.StringIO()):
            self.assertFalse(self.engine().generate_lora_voice(
                'A line.', '', {'type': 'lora', 'adapter_path': str(folder), 'seed': 1}, str(output)))
        self.assertEqual([], list(output.parent.iterdir()))

    def test_batch_lora_lines_go_through_the_worker_not_torch(self):
        folder = self.adapter()
        out_dir = self.root / 'lora-batch'
        out_dir.mkdir()
        chunks = [{'index': i, 'text': f'Line {i}.', 'speaker': 'L'} for i in range(2)]
        voice = {'L': {'type': 'lora', 'adapter_path': str(folder), 'seed': 4}}
        engine = self.engine()
        with self.ready(), patch.object(engine, '_local_batch_lora', side_effect=AssertionError('torch path')),                 contextlib.redirect_stdout(io.StringIO()):
            result = engine._mlx_batch(chunks, voice, str(out_dir), 'lora')
            routed = engine.generate_batch(chunks, voice, str(out_dir))
        self.assertEqual([0, 1], result['completed'])
        self.assertEqual([0, 1], sorted(routed['completed']))

    def test_missing_environment_fails_with_an_actionable_message(self):
        engine = tts.TTSEngine({'tts': {'mode': 'mlx', 'mlx_python': str(self.root / 'none' / 'python')}})
        output = self.root / 'line.wav'
        with patch.object(mlx_tts_backend, 'is_mlx_platform', return_value=True),              contextlib.redirect_stdout(io.StringIO()):
            result = engine.generate_voice_result('A line.', '', 'S', {'S': {'voice': 'Ryan'}}, str(output))
        self.assertFalse(result.success)
        self.assertIn('mlx_env', str(result.failure))
        self.assertFalse(output.exists())
        self.assertIsNone(engine._mlx_client)

    def test_batch_renders_each_line_through_the_worker(self):
        out_dir = self.root / 'batch'
        out_dir.mkdir()
        chunks = [{'index': 0, 'text': 'First line.', 'speaker': 'S'},
                  {'index': 1, 'text': 'FAIL line.', 'speaker': 'S'},
                  {'index': 2, 'text': 'Third line.', 'speaker': 'S'}]
        with self.ready(), contextlib.redirect_stdout(io.StringIO()):
            results = self.engine()._mlx_batch(chunks, {'S': {'voice': 'Ryan', 'seed': 1}}, str(out_dir), 'custom')
        self.assertEqual([0, 2], results['completed'])
        self.assertEqual([1], [index for index, _ in results['failed']])

    def test_idle_release_stops_the_worker(self):
        engine = self.engine()
        output = self.root / 'line.wav'
        with self.ready(), contextlib.redirect_stdout(io.StringIO()):
            self.assertTrue(engine.generate_custom_voice('A line.', '', 'S', {'S': {'voice': 'Ryan'}}, str(output)))
        process = self.client._process
        self.assertIsNotNone(process)
        self.assertTrue(engine.ensure_idle_local_models_released())
        self.assertIsNone(self.client._process)
        self.assertIsNotNone(process.poll())


if __name__ == '__main__':
    unittest.main()
