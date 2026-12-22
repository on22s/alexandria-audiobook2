"""Audio diagnostics must identify the operation without quoting submitted material."""
from contextlib import contextmanager, redirect_stderr, redirect_stdout
import io
import json
from pathlib import Path
import sys
import tempfile
import threading
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import project
import tts
from tests import test_chapter_export, test_chunk_generation_identity, test_speech_retry_integration
from validation_reporting import get_log_safe_value


TEXT = "HiddenPhrase from a synthetic line."
STYLE = "PrivateCue with emphasis"
SPEAKER = "Morgan"


class AudioLogPrivacyTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name) / "PrivateFolder"
        self.root.mkdir()
        self.output = str(self.root / "out.wav")
        self.engine = tts.TTSEngine({"tts": {"mode": "local", "device": "cpu"}})
        self.voices = {SPEAKER: {"voice": "Ryan"}}
        self.row = dict(index=7, text=TEXT, instruct=STYLE, speaker=SPEAKER)
        self.error = RuntimeError(f"{TEXT} {STYLE} {self.output}")

    @contextmanager
    def capture(self, *expected):
        output = io.StringIO()
        with redirect_stdout(output), redirect_stderr(output):
            yield
        self.check_log(output.getvalue(), *expected)

    def check_log(self, log, *expected):
        for marker in ("HiddenPhrase", "PrivateCue", "PrivateFolder"):
            self.assertNotIn(marker, log)
        for value in expected:
            self.assertIn(value, log)

    def test_chunk_and_parallel_results_keep_private_inputs_out_of_stdout(self):
        manager = test_chunk_generation_identity.ChunkGenerationIdentityTests().get_manager(self.root)
        manager.update_chunk(0, {"text": TEXT, "instruct": STYLE})
        voice = Mock(return_value=False)
        manager.engine = SimpleNamespace(generate_voice=voice)
        with self.capture("Generating chunk 0: speaker=A", f"instruct={len(STYLE)} chars",
                          f"text={len(TEXT)} chars"):
            result = manager.generate_chunks_parallel([0], max_workers=1)
        self.assertEqual([(0, "Generation returned False")], result["failed"])
        self.assertEqual((TEXT, STYLE), voice.call_args.args[:2])

        def render(index, chunk):
            if index == 2:
                raise self.error
            return (True, self.output) if index == 0 else (False, "CUDA out of memory " + TEXT)

        with patch.object(manager, "_generate_captured_chunk_audio", side_effect=render), \
                self.capture("Chunk 0 completed: out.wav", "Chunk 1 failed (VRAM)", "Chunk 2 error: RuntimeError"):
            result = manager.generate_chunks_parallel([0, 1, 2], max_workers=1)
        self.assertEqual([0], result["completed"])
        self.assertCountEqual([(1, "CUDA out of memory " + TEXT), (2, str(self.error))], result["failed"])

        # A failure that is not out-of-memory keeps its reason for the caller only.
        with patch.object(manager, "_generate_captured_chunk_audio",
                          return_value=(False, "Voice file unreadable " + TEXT)), \
                self.capture("Chunk 1 failed"):
            result = manager.generate_chunks_parallel([1], max_workers=1)
        self.assertEqual([(1, "Voice file unreadable " + TEXT)], result["failed"])

    def test_a_failed_chunk_prints_the_kind_of_failure(self):
        """The saved error keeps the whole text. The console gets a safe reason (#2969)."""
        manager = test_chunk_generation_identity.ChunkGenerationIdentityTests().get_manager(self.root)
        manager.update_chunk(0, {"text": TEXT, "speaker": SPEAKER})
        manager.engine = self.engine
        custom = {"type": "custom", "voice": "Ryan"}
        for voice, error, kind in (
                (custom, TimeoutError(TEXT), "timeout "),
                (custom, FileNotFoundError(self.output), "missing_asset "),
                (custom, self.error, ""),
                ({"type": "lora"}, None, "missing_configuration ")):
            with self.subTest(kind=kind or "unknown"):
                Path(manager.voice_config_path).write_text(json.dumps({SPEAKER: voice}))
                model = SimpleNamespace(generate_custom_voice=Mock(side_effect=error))
                output = io.StringIO()
                with patch.object(self.engine, "_init_local_custom", return_value=model), redirect_stdout(output):
                    [(index, message)] = manager.generate_chunks_parallel([0], max_workers=1)["failed"]
                self.assertEqual(message, manager.load_chunks()[index]["error"])
                self.assertIn(f"Chunk 0 failed: {kind}{get_log_safe_value(message, allow_label=False)}",
                              output.getvalue().splitlines())
                self.check_log(output.getvalue())

        # A name alone is private too. A fixed message is not, so the console shows it as it is.
        for reason, shown in ((SPEAKER, get_log_safe_value(SPEAKER, allow_label=False)),
                              (project.GENERATION_INPUTS_CHANGED, project.GENERATION_INPUTS_CHANGED)):
            with patch.object(manager, "_generate_captured_chunk_audio", return_value=(False, reason)), \
                    self.capture("Chunk 0 failed: " + shown):
                manager.generate_chunks_parallel([0], max_workers=1)

    def test_batch_publication_and_decode_keep_names_even_on_file_errors(self):
        manager = project.ProjectManager(str(self.root))
        with patch.object(manager, "get_existing_chunk_audio_path", side_effect=self.error), \
                self.capture("Error loading audio segment clip.wav: RuntimeError"):
            self.assertIsNone(manager.get_chunk_audio_segment({"audio_path": r"C:\PrivateFolder\clip.wav"}))
        with patch("project.validate_generated_audio"), \
                patch.object(manager, "_publish_generated_chunk_audio", side_effect=[self.output, self.error]), \
                patch.object(manager, "_update_generation_fields", return_value={}), \
                self.capture("Chunk 7 completed: out.wav", "Error processing chunk 7: RuntimeError"):
            for expected in (("completed", 7, self.output), ("failed", 7, str(self.error))):
                (self.root / "temp_batch_7.wav").touch()
                self.assertEqual(expected, manager._finalize_completed_chunk(7, {7: self.row}))

    def test_local_generation_and_empty_audio_preserve_provider_text(self):
        engine = self.engine
        model = Mock()
        model.generate_custom_voice.side_effect = [([], 24000), self.error]
        model.generate_voice_clone.side_effect = [([], 24000), self.error] * 2
        data = {"adapter_path": str(self.root / "adapter")}
        with patch.object(engine, "_init_local_custom", return_value=model), \
                patch.object(engine, "_init_local_clone", return_value=model), \
                patch.object(engine, "_get_clone_prompt", return_value=[]), \
                patch.object(engine, "_ensure_local_lora_generation", return_value=(model, [])):
            for label, generate, args in (
                    ("[local]", engine._local_generate_custom, (STYLE, SPEAKER, self.voices)),
                    ("[local clone]", engine._local_generate_clone, (SPEAKER, self.voices)),
                    ("[local lora]", engine._generate_lora_voice_prepared, (STYLE, data))):
                with self.subTest(label=label), self.capture(
                        label, f"text={len(TEXT)} chars", f"No audio generated for {len(TEXT)} chars",
                        "RuntimeError", "adapter=adapter" if label == "[local lora]" else SPEAKER):
                    for _ in range(2):
                        self.assertFalse(generate(TEXT, *args, self.output))
        self.assertEqual(STYLE, model.generate_custom_voice.call_args.kwargs["instruct"])
        for call in model.generate_custom_voice.call_args_list + model.generate_voice_clone.call_args_list:
            self.assertEqual(TEXT, call.kwargs["text"])

    def test_external_missing_empty_and_failed_predictions(self):
        empty = self.root / "empty.wav"
        empty.touch()
        client = Mock()
        client.predict_compatible.side_effect = [(None,), (str(empty),), self.error, self.error]
        reference = self.root / "reference.wav"
        voices = {SPEAKER: {"ref_audio": str(reference), "ref_text": STYLE}}
        with patch.object(self.engine, "_external_endpoint", return_value=(client, threading.Lock())), \
                patch.dict(sys.modules, {"gradio_client": SimpleNamespace(handle_file=str)}), \
                self.capture("[external]", SPEAKER, f"instruct={len(STYLE)} chars", f"text={len(TEXT)} chars",
                             f"No audio file generated for {len(TEXT)} chars",
                             f"audio file is empty for {len(TEXT)} chars", "reference.wav", "RuntimeError"):
            for _ in range(3):
                self.assertFalse(self.engine._external_generate_custom(TEXT, STYLE, SPEAKER, self.voices, self.output))
            for _ in range(2):
                self.assertFalse(self.engine._external_generate_clone(TEXT, SPEAKER, voices, self.output))
                reference.touch()
        self.assertEqual(4, client.predict_compatible.call_count)
        self.assertEqual(TEXT, client.predict_compatible.call_args_list[0].kwargs["text"])
        self.assertEqual((STYLE, TEXT), client.predict_compatible.call_args.args[1:3])

    def test_design_and_mlx_errors_omit_description_and_worker_payload(self):
        client = Mock()
        client.request.side_effect = [self.error, tts.MLXBackendUnavailable(str(self.error))]
        with patch.object(self.engine, "get_voice_backend", return_value="mlx"), \
                patch.object(self.engine, "_get_mlx_client", return_value=client), \
                self.capture(f"description={len(STYLE)} chars", f"[mlx design] generating for text={len(TEXT)} chars",
                             "RuntimeError", "MLXBackendUnavailable"):
            for _ in range(2):
                with self.assertRaisesRegex(RuntimeError, "VoiceDesign generation failed"):
                    self.engine.generate_voice_design(STYLE, TEXT, preview_path=self.output)
        payload = client.request.call_args.args[0]
        self.assertEqual((TEXT, STYLE), (payload["text"], payload["instruct"]))

    def test_cached_model_retry_and_lora_switch_keep_only_names(self):
        engine = self.engine
        cache = str(self.root / "snapshot")
        loader = Mock()
        model = SimpleNamespace(model=SimpleNamespace(talker=object()))
        loader.from_pretrained.side_effect = [self.error, model, model]
        with patch.object(tts.TTSEngine, "_resolve_local_model_path", side_effect=[cache, None]), \
                patch("synthesis_recovery_native.capture_native_recovery_load", return_value=None), \
                self.capture("local cache: snapshot", "RuntimeError", "downloading snapshot"):
            for _ in range(2):
                self.assertIs(model, engine._load_model_attempt(loader, cache, {}))
        self.assertEqual(3, loader.from_pretrained.call_count)
        engine._local_lora_model = object()
        engine._lora_adapter_path = str(self.root / "prior")
        adapter = str(self.root / "next")
        with patch.dict(sys.modules, {"qwen_tts": Mock(), "peft": Mock(), "torch": Mock()}), \
                patch("device_utils.compute_dtype", return_value="float32"), \
                patch("device_utils.get_attention_load_kwargs", return_value={}), \
                patch.object(engine, "_enable_rocm_optimizations"), patch.object(engine, "_clear_gpu_cache"), \
                patch.object(engine, "_load_model", return_value=model), \
                patch.object(engine, "_compile_codec"), \
                self.capture("previous LoRA adapter (prior)", "LoRA adapter loaded from next"):
            self.assertIs(model, engine._init_local_lora(adapter, "a" * 64))
        self.assertEqual(adapter, engine._lora_adapter_path)

    def test_failed_builtin_adapter_in_single_and_batch(self):
        path = str(self.root / "builtin_missing")
        data = {"type": "lora", "adapter_path": path}
        with patch("hf_utils.download_builtin_adapter", side_effect=self.error) as download, \
                patch.object(self.engine, "_clear_gpu_cache"), \
                self.capture("Auto-download failed for builtin_missing: RuntimeError",
                             "adapter path not found: builtin_missing"):
            self.assertFalse(self.engine._generate_lora_voice_prepared(TEXT, STYLE, data, self.output))
            result = self.engine._local_batch_lora([self.row], {SPEAKER: data}, str(self.root))
        self.assertEqual(2, download.call_count)
        self.assertEqual([(7, "Adapter not found: " + path)], result["failed"])

    def test_cleanup_logs_keep_filenames_and_error_types(self):
        preview = str(self.root / "preview.wav")
        with patch.object(self.engine, "generate_voice_design", return_value=(preview, 24000)), \
                patch("shutil.copy2"), patch("tts.publish_audio_output", return_value=True), \
                patch("tts.os.remove", side_effect=PermissionError(self.output)), self.assertLogs("tts") as logs:
            tts._remove_staging_audio(self.output)
            self.assertTrue(self.engine._generate_design_voice_prepared(TEXT, STYLE, {}, self.output))
        self.check_log("\n".join(logs.output), "Pending audio cleanup failed at out.wav",
                       "Design staging cleanup failed at out.wav.pending.", "preview.wav", "PermissionError")

    def test_chapter_progress_omits_heading_and_encoder_logs_omit_stderr(self):
        manager, chunks = test_chapter_export._project(str(self.root))
        chunks[0]["text"] = "Chapter 1 HiddenPhrase"
        manager.save_chunks(chunks)
        messages = []
        with patch("m4b_encode.encode_m4b", return_value=(7, str(self.error))), \
                self.capture("FFmpeg failed (exit 7,"):
            self.assertEqual((False, "FFmpeg failed (exit 7)"), manager.merge_m4b(progress_callback=messages.append))
            success, detail = manager.export_chapters(fmt="wav", progress_callback=messages.append)
            self.assertTrue(success, detail)
        self.check_log("\n".join(messages), "Writing chapter 1", "FFmpeg failed (exit 7,")

    def test_batch_failures_return_the_original_diagnostic_without_printing_it(self):
        model = Mock()
        model.generate_custom_voice.side_effect = self.error
        model.generate_voice_clone.side_effect = self.error
        model._tokenize_texts.return_value = [object()]
        prompt = [SimpleNamespace(ref_code=None, ref_text=STYLE)]
        adapter = str(self.root / "speaker")
        voices = {SPEAKER: {"adapter_path": adapter}}
        engine = self.engine
        with patch.object(engine, "_init_local_custom", return_value=model), \
                patch.object(engine, "_init_local_clone", return_value=model), \
                patch.object(engine, "_clear_gpu_cache"), patch.object(engine, "_estimate_max_batch_size", return_value=1), \
                patch.object(engine, "_get_clone_prompt", side_effect=[prompt, self.error]), \
                patch.object(engine, "_ensure_local_lora_generation", side_effect=[(model, prompt), self.error]), \
                patch("torch.cuda.is_available", return_value=False), \
                self.capture("Warmup failed", "Sub-batch 1 failed: RuntimeError", "Error building clone prompt",
                             "Error loading LoRA adapter speaker", "Error saving chunk 7: RuntimeError"):
            for generate, prefix in ((engine._local_batch_custom, "Batch error: "),
                                     (engine._local_batch_clone, "Batch error: "),
                                     (engine._local_batch_clone, ""),
                                     (engine._local_batch_lora, "Batch error: "),
                                     (engine._local_batch_lora, "")):
                result = generate([self.row], voices, str(self.root))
                self.assertEqual([(7, prefix + str(self.error))], result["failed"])
            with patch.object(engine, "_save_wav", side_effect=self.error):
                result, _ = engine.save_batch_waveforms([[1]], [7], 24000, str(self.root))
                self.assertEqual([(7, str(self.error))], result["failed"])

    def test_external_connection_and_worker_failure_omit_url_and_traceback_text(self):
        endpoint = "https://example.invalid/PrivateFolder/"
        self.addCleanup(self.engine.close_external)
        with patch("tts.create_external_client") as create, \
                self.capture("Connecting to TTS server", "External TTS client ready", "External TTS request failed"):
            self.engine._external_endpoint(endpoint)
            self.assertEqual(endpoint, create.call_args.args[0])
            self.assertFalse(self.engine._external_single(Mock(side_effect=self.error), self.output))

    def test_project_recovery_omits_backup_directory_and_staging_errors(self):
        manager = project.ProjectManager(str(self.root))
        Path(manager.chunks_path).write_bytes(b"{")
        with self.assertLogs("project") as logs:
            self.assertEqual([], manager.load_chunks())
        self.check_log(str(logs.output), "chunks.json.corrupt")
        self.assertEqual(b"{", Path(manager.chunks_path + ".corrupt").read_bytes())
        result = {"errors": [str(self.error)]}
        with patch("project.reclaim_export_staging", return_value=result), self.assertLogs("AlexandriaUI") as logs:
            self.assertIs(result, project._reclaim_export_staging(str(self.root)))
        self.check_log(str(logs.output), "Export staging recovery")
        with patch("project.TTSEngine", side_effect=self.error), self.capture("Failed to initialize TTS engine"):
            self.assertIsNone(manager.get_engine())

    def test_retry_decision_failure_keeps_the_previous_audio_and_omits_error_text(self):
        fixture = test_speech_retry_integration.SpeechRetryIntegrationTests()
        with fixture.retry_fixture() as (root, manager, before, prior, _):
            verify, _ = fixture.sequence_verifier(root, before, prior, ["mismatch"])
            with patch("speech_verification.verify_finished_speech", side_effect=verify), \
                    patch("speech_retry.get_speech_retry_decision", side_effect=self.error), \
                    self.capture("Could not evaluate speech-retry eligibility", "RuntimeError"):
                self.assertFalse(fixture.generate(manager, "single"))
            fixture.assert_prior(root, manager, before, prior)

    def test_backend_and_compiler_failures_omit_configuration_paths(self):
        engine = self.engine
        torch = Mock()
        torch.compile.side_effect = self.error
        torch.cuda.mem_get_info.side_effect = self.error
        engine._local_custom_model = object()
        with patch.dict(sys.modules, {"torch": torch}), patch.object(engine, "_vram_snapshot"), \
                patch.object(engine, "_clear_gpu_cache"), patch.object(engine, "_release_local_model_family") as release, \
                self.capture("Codec compilation FAILED", "Cannot size local model capacity", "unsupported TTS backend"):
            engine._compile_codec(Mock())
            engine._release_inactive_local_models("clone", "cuda", None)
            release.assert_called_once_with("custom")
            engine._mode = self.output
            self.assertFalse(engine._generate_voice_prepared(TEXT, STYLE, SPEAKER, self.voices, self.output))
