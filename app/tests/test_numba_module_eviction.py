"""Regression tests ensuring scoped test module providers do not evict lazy imports."""
import contextlib
import io
import json
from pathlib import Path
import subprocess
import sys
from types import ModuleType
import unittest
from unittest.mock import patch

import train_lora
import tts
from tests.test_support import apply_test_module_providers


APP_DIR = Path(__file__).resolve().parent.parent


class ApplyTestModuleProvidersTests(unittest.TestCase):
    def test_restores_existing_absent_and_tombstone_keys_while_retaining_lazy_imports(self):
        existing_key = '_aa2_test_provider_existing'
        absent_key = '_aa2_test_provider_absent'
        tombstone_key = '_aa2_test_provider_tombstone'
        absent_tombstone_key = '_aa2_test_provider_absent_tombstone'
        lazy_key = '_aa2_test_provider_lazy_import'

        original_existing = ModuleType(existing_key)
        replacement_existing = ModuleType(existing_key)
        replacement_absent = ModuleType(absent_key)
        replacement_tombstone = ModuleType(tombstone_key)
        lazy_module = ModuleType(lazy_key)

        for key in (existing_key, absent_key, tombstone_key, absent_tombstone_key, lazy_key):
            sys.modules.pop(key, None)

        sys.modules[existing_key] = original_existing
        sys.modules[tombstone_key] = None
        try:
            providers = {
                existing_key: replacement_existing,
                absent_key: replacement_absent,
                tombstone_key: replacement_tombstone,
                absent_tombstone_key: None,
            }
            with apply_test_module_providers(providers):
                self.assertIs(sys.modules[existing_key], replacement_existing)
                self.assertIs(sys.modules[absent_key], replacement_absent)
                self.assertIs(sys.modules[tombstone_key], replacement_tombstone)
                self.assertIn(absent_tombstone_key, sys.modules)
                self.assertIsNone(sys.modules[absent_tombstone_key])
                # Mutating caller's dict after entry must not affect teardown.
                providers[existing_key] = ModuleType('_aa2_mutated')
                providers[lazy_key] = ModuleType('_aa2_mutated_lazy')
                # Simulate an unrelated lazy import triggered inside the scope.
                sys.modules[lazy_key] = lazy_module

            self.assertIs(sys.modules[existing_key], original_existing)
            self.assertNotIn(absent_key, sys.modules)
            self.assertIn(tombstone_key, sys.modules)
            self.assertIsNone(sys.modules[tombstone_key])
            self.assertNotIn(absent_tombstone_key, sys.modules)
            self.assertIs(sys.modules.get(lazy_key), lazy_module)
        finally:
            for key in (existing_key, absent_key, tombstone_key, absent_tombstone_key, lazy_key):
                sys.modules.pop(key, None)

    def test_restores_keys_and_retains_lazy_imports_on_exception(self):
        existing_key = '_aa2_test_exc_existing'
        absent_key = '_aa2_test_exc_absent'
        tombstone_key = '_aa2_test_exc_tombstone'
        lazy_key = '_aa2_test_exc_lazy'

        original_existing = ModuleType(existing_key)
        lazy_module = ModuleType(lazy_key)

        for key in (existing_key, absent_key, tombstone_key, lazy_key):
            sys.modules.pop(key, None)

        sys.modules[existing_key] = original_existing
        sys.modules[tombstone_key] = None
        try:
            with self.assertRaisesRegex(RuntimeError, 'boom'):
                with apply_test_module_providers({
                    existing_key: ModuleType(existing_key),
                    absent_key: ModuleType(absent_key),
                    tombstone_key: ModuleType(tombstone_key),
                }):
                    sys.modules[lazy_key] = lazy_module
                    raise RuntimeError('boom')

            self.assertIs(sys.modules[existing_key], original_existing)
            self.assertNotIn(absent_key, sys.modules)
            self.assertIn(tombstone_key, sys.modules)
            self.assertIsNone(sys.modules[tombstone_key])
            self.assertIs(sys.modules.get(lazy_key), lazy_module)
        finally:
            for key in (existing_key, absent_key, tombstone_key, lazy_key):
                sys.modules.pop(key, None)


class NativeModuleEvictionRegressionTests(unittest.TestCase):
    def _assert_lazy_import_retained(self, target_obj, attr_name, test_cls, method_name):
        original = getattr(target_obj, attr_name)
        sentinels = []

        def wrapped(*args, **kwargs):
            name = f'_aa2_lazy_probe_{method_name}_{len(sentinels)}'
            module = ModuleType(name)
            sys.modules[name] = module
            sentinels.append((name, module))
            return original(*args, **kwargs)

        try:
            with patch.object(target_obj, attr_name, wrapped), contextlib.redirect_stdout(io.StringIO()):
                result = unittest.TestResult()
                test_cls(method_name).run(result)
            self.assertTrue(
                result.wasSuccessful(),
                f'{test_cls.__name__}.{method_name} failed: '
                f'failures={result.failures} errors={result.errors}',
            )
            self.assertGreater(len(sentinels), 0, f'{attr_name} was not invoked')
            evicted = [name for name, mod in sentinels if sys.modules.get(name) is not mod]
            self.assertEqual(
                [],
                evicted,
                f'{test_cls.__name__}.{method_name} evicted unrelated lazy imports: {evicted}',
            )
        finally:
            for name, _ in sentinels:
                sys.modules.pop(name, None)

    def test_native_batch_root_aliases_preserves_lazy_submodules_across_both_provider_contexts(self):
        from tests.test_native_batch_root_aliases import NativeBatchRootAliasTests

        for method_name in (
            'test_pronunciation_source_never_overrides_native_voice_seed_or_receipt',
            'test_actual_native_provider_receives_canonical_custom_clone_design_and_ensemble',
        ):
            with self.subTest(method=method_name):
                self._assert_lazy_import_retained(
                    tts.TTSEngine, 'generate_batch', NativeBatchRootAliasTests, method_name,
                )

    def test_sibling_ensemble_and_training_tests_preserve_lazy_submodules(self):
        from tests.test_batch_style_timeline import BatchStyleTimelineTests
        from tests.test_dataset_metadata import DatasetMetadataTrainingTests
        from tests.test_occurrence_pronunciation_generation import OccurrenceGenerationTests
        from tests.test_synthesis_window_dispatch import SynthesisWindowDispatchTests

        cases = (
            (
                tts.TTSEngine,
                'generate_batch',
                BatchStyleTimelineTests,
                'test_design_dynamic_narrator_and_ensemble_receive_actual_resolved_style_prompts',
            ),
            (
                tts.TTSEngine,
                'generate_batch',
                SynthesisWindowDispatchTests,
                'test_all_builtin_voice_paths_split_canonical_occurrence_and_shared_words_once',
            ),
            (
                tts.TTSEngine,
                'generate_batch',
                OccurrenceGenerationTests,
                'test_scoped_native_public_direct_and_batch_paths_prepare_once_for_all_voice_kinds',
            ),
            (
                train_lora,
                'load_dataset',
                DatasetMetadataTrainingTests,
                'test_load_dataset_rejects_every_malformed_row_before_reference_or_tokenizer',
            ),
            (
                train_lora,
                'train',
                DatasetMetadataTrainingTests,
                'test_train_rejects_invalid_metadata_before_loading_base_model',
            ),
        )
        for target_obj, attr_name, test_cls, method_name in cases:
            with self.subTest(test=f'{test_cls.__name__}.{method_name}'):
                self._assert_lazy_import_retained(target_obj, attr_name, test_cls, method_name)

    def test_native_batch_root_aliases_does_not_evict_real_numba_or_librosa_submodules_in_fresh_process(self):
        probe = """
import contextlib, io, json, sys, unittest
from unittest.mock import patch
import tts
from tests.test_native_batch_root_aliases import NativeBatchRootAliasTests

native_prefixes = ('numba', 'librosa', 'llvmlite')
peak = set()
orig_generate_batch = tts.TTSEngine.generate_batch

def wrapped_generate_batch(self, *args, **kwargs):
    try:
        return orig_generate_batch(self, *args, **kwargs)
    finally:
        peak.update(k for k in sys.modules if k.startswith(native_prefixes))

with patch.object(tts.TTSEngine, 'generate_batch', wrapped_generate_batch), contextlib.redirect_stdout(io.StringIO()):
    result = unittest.TestResult()
    NativeBatchRootAliasTests(
        'test_actual_native_provider_receives_canonical_custom_clone_design_and_ensemble'
    ).run(result)

after = {k for k in sys.modules if k.startswith(native_prefixes)}
evicted = sorted(peak - after)
print(json.dumps({
    'ok': result.wasSuccessful(),
    'peak_count': len(peak),
    'after_count': len(after),
    'evicted_count': len(evicted),
    'evicted_sample': evicted[:10],
}))
"""
        proc = subprocess.run(
            [sys.executable, '-c', probe],
            cwd=str(APP_DIR),
            capture_output=True,
            text=True,
            timeout=120,
            check=False,
        )
        self.assertEqual(0, proc.returncode, f'probe failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}')
        payload = json.loads(proc.stdout.strip().splitlines()[-1])
        self.assertTrue(payload['ok'], payload)
        self.assertGreater(payload['peak_count'], 0, payload)
        self.assertEqual(0, payload['evicted_count'], payload)

    def test_migrated_scipy_and_soundfile_tests_retain_lazy_imports_in_fresh_processes(self):
        # #3529: verify migrated provider scopes retain scipy, soundfile, _cffi_backend,
        # and unrelated pure-Python lazy imports in fresh interpreter runs.
        probe = """
import contextlib, io, json, sys, unittest
from unittest.mock import patch
import tests.test_support as test_support

module_name, test_id, expected_prefix = sys.argv[1], sys.argv[2], sys.argv[3]
prefixes = ('scipy', 'soundfile', '_cffi_backend', 'aiofiles')
peak = set()
scope_calls = 0
orig_dict = unittest.mock.patch.dict
orig_apply = test_support.apply_test_module_providers

def fail_on_sys_modules(in_dict, *args, **kwargs):
    if in_dict is sys.modules:
        raise AssertionError('unexpected patch.dict(sys.modules)')
    return orig_dict(in_dict, *args, **kwargs)

@contextlib.contextmanager
def tracked_apply(providers):
    global scope_calls
    scope_calls += 1
    with orig_apply(providers):
        try:
            yield
        finally:
            peak.update(k for k in sys.modules if k.startswith(prefixes))

with patch.object(unittest.mock.patch, 'dict', fail_on_sys_modules), \
        patch.object(test_support, 'apply_test_module_providers', tracked_apply), \
        contextlib.redirect_stdout(io.StringIO()):
    suite = unittest.defaultTestLoader.loadTestsFromName(f'{module_name}.{test_id}')
    result = unittest.TestResult()
    suite.run(result)
after = {k for k in sys.modules if k.startswith(prefixes)}
print(json.dumps({
    'ok': result.wasSuccessful(),
    'runs': result.testsRun,
    'scope_calls': scope_calls,
    'peak_count': len(peak),
    'has_expected': (not expected_prefix) or any(k.startswith(expected_prefix) for k in after),
    'evicted': sorted(peak - after),
    'failures': len(result.failures),
    'errors': len(result.errors),
}))
"""
        cases = (
            ('tests.test_speaker_similarity', 'TestSpeakerSimilarity.test_embedding_decodes_and_resamples_without_torchaudio', 'scipy'),
            ('tests.test_speaker_similarity', 'TestSpeakerSimilarity.test_empty_audio_fails_loudly', 'scipy'),
            ('tests.test_ecapa_portable_cache', 'EcapaPortableCacheTests.test_worker_copies_yaml_without_using_checkout_placeholder_or_symlinks', 'soundfile'),
            ('tests.test_retrain_completion', 'RetrainCompletionTests.test_actual_resume_retries_failed_adapter_and_retains_completed_measurement', 'soundfile'),
            ('tests.test_retrain_artifact_completion', 'RetrainArtifactTests.test_actual_producer_publishes_bound_full_vectors_and_reusable_artifacts', 'soundfile'),
            ('tests.test_experiment_cohort_isolation', 'TraitCohortTests.test_rejects_mismatched_book_and_folder_counts', ''),
            ('tests.test_project_narrator_context', 'ProjectNarratorContextTests.test_single_parallel_and_fast_batch_use_every_supported_selector_and_narrator_alias', ''),
        )
        for module_name, test_id, expected_prefix in cases:
            with self.subTest(test=f'{module_name}.{test_id}'):
                proc = subprocess.run(
                    [sys.executable, '-c', probe, module_name, test_id, expected_prefix],
                    cwd=str(APP_DIR),
                    capture_output=True,
                    text=True,
                    timeout=120,
                    check=False,
                )
                self.assertEqual(0, proc.returncode, f'probe failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}')
                payload = json.loads(proc.stdout.strip().splitlines()[-1])
                self.assertTrue(payload['ok'], payload)
                self.assertEqual(1, payload['runs'], payload)
                self.assertGreater(payload['scope_calls'], 0, payload)
                self.assertEqual([], payload['evicted'], payload)
                self.assertTrue(payload['has_expected'], payload)
                if expected_prefix:
                    self.assertGreater(payload['peak_count'], 0, payload)
