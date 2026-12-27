import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch
from hypothesis import example, given, strategies as st
from tests import hypothesis_profile  # noqa: F401
from tests import test_preparer_run_state as support
import zanoba_preparer_runtime

preparer = support.preparer
ROOT = Path(__file__).resolve().parents[2]


class PreparerGpuLoggingTests(unittest.TestCase):
    def test_success_reports_responsiveness_without_claiming_offload(self):
        for metadata in ({}, {'device': 'cpu'}, {'device': 'cuda'}):
            with self.subTest(metadata=metadata):
                llm = SimpleNamespace(n_gpu_layers=99, metadata=metadata,
                                      create_chat_completion=Mock(return_value={}))
                with patch.object(zanoba_preparer_runtime, 'Llama', return_value=llm) as constructor, self.assertLogs('alexandria', 'DEBUG') as logs:
                    self.assertIs(llm, preparer._load_llm('fixture.gguf'))
                text = '\n'.join(logs.output)
                self.assertNotIn('GPU inference verified', text)
                self.assertNotIn('GPU Layers Loaded', text)
                self.assertNotIn('cuda (via n_gpu_layers=-1)', text)
                self.assertNotIn('Reported model device:', text)
                self.assertIn('Requested GPU layers: 99', text)
                self.assertIn('Model responsiveness verified', text)
                self.assertEqual(99, constructor.call_args.kwargs['n_gpu_layers'])
                llm.create_chat_completion.assert_called_once_with(
                    messages=[{'role': 'user', 'content': 'test'}], max_tokens=1)

    @example(has_offload_api=True, offload_enabled=True, lib_names=('libggml-cuda.so',))
    @example(has_offload_api=True, offload_enabled=False, lib_names=('libggml-hip.so',))
    @example(has_offload_api=False, offload_enabled=False, lib_names=('ggml-cuda.dll',))
    @example(has_offload_api=False, offload_enabled=False, lib_names=())
    @given(
        has_offload_api=st.booleans(),
        offload_enabled=st.booleans(),
        lib_names=st.lists(
            st.sampled_from((*preparer._GPU_BACKEND_LIBS, 'libggml-cpu.so', 'libllama.so')),
            unique=True,
        ),
    )
    def test_gpu_offload_detection_honors_api_and_non_rocm_backends(
        self, has_offload_api, offload_enabled, lib_names
    ):
        with tempfile.TemporaryDirectory() as tmp:
            pkg = Path(tmp) / 'llama_cpp'
            lib_dir = pkg / 'lib'
            lib_dir.mkdir(parents=True)
            for name in lib_names:
                (lib_dir / name).write_bytes(b'')
            attrs = {'__file__': str(pkg / '__init__.py')}
            if has_offload_api:
                attrs['llama_supports_gpu_offload'] = lambda flag=offload_enabled: flag
            mod = SimpleNamespace(**attrs)
            # A GPU library settles it. The call would start the GPU runtime, and it
            # says False when a GPU build can't see the card at this moment.
            expected = (any(name in preparer._GPU_BACKEND_LIBS for name in lib_names)
                        or (has_offload_api and offload_enabled))
            self.assertEqual(expected, preparer._llama_supports_gpu_offload(mod))

    def test_gpu_library_answers_without_starting_the_gpu_runtime(self):
        with tempfile.TemporaryDirectory() as tmp:
            (Path(tmp) / 'lib').mkdir()
            (Path(tmp) / 'lib' / 'libggml-hip.so').write_bytes(b'')
            checker = Mock(return_value=False)
            mod = SimpleNamespace(__file__=str(Path(tmp) / '__init__.py'), llama_supports_gpu_offload=checker)
            self.assertTrue(preparer._llama_supports_gpu_offload(mod))
            checker.assert_not_called()

    def test_startup_warning_stays_silent_for_cuda_build_and_warns_for_cpu_only_on_gpu(self):
        cases = (
            ('nvidia_cuda_build', True, True, 'NVIDIA', False, None),
            ('nvidia_cpu_only', False, True, 'NVIDIA', True, 'NVIDIA'),
            ('amd_cpu_only', False, True, 'AMD (ROCm)', True, 'AMD (ROCm)'),
            ('cpu_only_no_gpu', False, False, None, False, None),
        )
        for label, offload, has_gpu, vendor, expect_warn, expect_vendor in cases:
            with self.subTest(label=label), tempfile.TemporaryDirectory() as tmp:
                stub = Path(tmp)
                pkg = stub / 'llama_cpp'
                (pkg / 'lib').mkdir(parents=True)
                (pkg / '__init__.py').write_text(
                    'class Llama:\n    pass\n'
                    f'def llama_supports_gpu_offload():\n    return {offload!r}\n',
                    encoding='utf-8',
                )
                (stub / 'gpu_stats.py').write_text(
                    'def run_rocm_smi_json(*a, **k): return None\n'
                    f'def system_has_gpu(): return ({has_gpu!r}, {vendor!r})\n'
                    'def rocm_smi_utilization(*a, **k): return None\n',
                    encoding='utf-8',
                )
                env = {
                    **os.environ,
                    'PYTHONPATH': str(stub) + os.pathsep + str(ROOT),
                }
                result = subprocess.run(
                    [sys.executable, '-W', 'always', '-c',
                     'import alexandria_preparer_rocm_compatible'],
                    env=env, capture_output=True, text=True, timeout=30,
                )
                self.assertEqual(0, result.returncode, result.stdout + result.stderr)
                if expect_warn:
                    self.assertIn('CPU-only build', result.stderr)
                    self.assertIn(expect_vendor, result.stderr)
                    if vendor == 'NVIDIA':
                        self.assertNotIn('ROCm', result.stderr)
                else:
                    self.assertNotIn('CPU-only build', result.stderr)

    def test_broken_pipe_retry_preserves_the_requested_layers(self):
        llm = SimpleNamespace(n_gpu_layers=99, metadata={}, create_chat_completion=Mock())
        with patch.object(zanoba_preparer_runtime, 'Llama', side_effect=[BrokenPipeError(), llm]) as constructor, self.assertLogs('alexandria', 'DEBUG') as logs:
            self.assertIs(llm, preparer._load_llm('fixture.gguf'))
        self.assertEqual([99, 99], [call.kwargs['n_gpu_layers'] for call in constructor.call_args_list])
        self.assertEqual([True, False], [call.kwargs['verbose'] for call in constructor.call_args_list])
        self.assertNotIn('GPU inference verified', '\n'.join(logs.output))

    def test_failed_warmup_is_not_reported_as_verified(self):
        llm = SimpleNamespace(n_gpu_layers=99, metadata={},
                              create_chat_completion=Mock(side_effect=RuntimeError('warmup failed')))
        with patch.object(zanoba_preparer_runtime, 'Llama', return_value=llm), self.assertLogs('alexandria', 'DEBUG') as logs:
            with self.assertRaisesRegex(RuntimeError, 'warmup failed'):
                preparer._load_llm('fixture.gguf')
        self.assertNotIn('responsiveness verified', '\n'.join(logs.output))

    def test_native_annotation_saves_audio_without_unproven_gpu_claims(self):
        with self.assertLogs('alexandria', 'DEBUG') as logs:
            support.PreparerFallbackContextTests(
                'test_full_and_tail_fallbacks_use_only_preceding_text_and_save_audio'
            ).test_full_and_tail_fallbacks_use_only_preceding_text_and_save_audio()
        text = '\n'.join(logs.output)
        self.assertNotIn('GPU inference confirmed', text)
        self.assertNotIn('Device: GPU (CUDA/ROCm acceleration)', text)
        self.assertNotIn('GPU Layers: All (-1', text)
        self.assertIn('Requested GPU layers: 99', text)
