"""Exercise the adapter fixture's spawn path even on Linux."""
from collections import Counter
import importlib
import os
from pathlib import Path
import pickle
import sys
import tempfile
import unittest
from unittest.mock import Mock, patch

from tests import test_support


_DEVICE_MASK = {"CUDA_VISIBLE_DEVICES": "", "HIP_VISIBLE_DEVICES": "", "ROCR_VISIBLE_DEVICES": ""}


def _run_without_device_mask(*args):
    # Reproduce the missing empty values in a fresh Windows interpreter.
    for name in _DEVICE_MASK:
        os.environ.pop(name, None)
    test_support._run_adapter_fixture_process(*args)


def _report_device_mask(report):
    report.write_text(repr({name: os.environ.get(name) for name in _DEVICE_MASK}))


def _report_preloads(report):
    report.write_text(" ".join(name for name in ("peft", "safetensors") if sys.modules.get(name) is not None))


def _report_peft_import_blocked(report):
    try:
        importlib.import_module("peft")
    except ModuleNotFoundError:
        report.write_text("blocked")
    else:
        report.write_text("imported")


def _report_http_imports(report):
    importlib.import_module("tests.promotion_crash_child")
    names = ("fastapi", "routers.lora", "app.routers.lora")
    report.write_text(" ".join(name for name in names if name in sys.modules))


def _run_without_peft(*args):
    # Block imports before the real handshake, including target unpickling.
    sys.modules["peft"] = None
    test_support._run_adapter_fixture_process(*args)


class AdapterSpawnTests(unittest.TestCase):
    def check_imports(self, target, expected, **options):
        with tempfile.TemporaryDirectory() as directory:
            report = Path(directory) / "imports"
            child = test_support.start_adapter_fixture_process(target, report, **options)
            try:
                child.join(test_support.HANG_SECONDS)
                self.assertEqual(0, child.exitcode)
                self.assertEqual(expected, report.read_text())
            finally:
                if child.is_alive():
                    child.kill()
                    child.join(5)

    def test_spawn_applies_missing_empty_device_mask_before_running_target(self):
        with patch.dict(os.environ, _DEVICE_MASK), \
             patch.object(test_support, "_ADAPTER_PLATFORM", "win32"), \
             patch.object(test_support, "_run_adapter_fixture_process", _run_without_device_mask):
            self.check_imports(_report_device_mask, repr(_DEVICE_MASK))

    def test_fresh_child_skips_preload_check_and_restores_empty_device_mask(self):
        ready, report = Mock(), Mock()
        with patch.object(os, "environ", {}), patch.dict(sys.modules), \
             patch.object(tempfile, "tempdir", None), \
             patch.object(test_support, "get_stale_preload_variables") as check:
            test_support._run_adapter_fixture_process(
                ready, _DEVICE_MASK, pickle.dumps(_report_device_mask), (report,),
                preload_peft=False, check_stale_preload=False)
        check.assert_not_called()
        ready.set.assert_called_once_with()
        report.write_text.assert_called_once_with(repr(_DEVICE_MASK))

    def test_forkserver_rejects_missing_empty_device_mask_before_ready_by_default(self):
        ready = Mock()
        with patch.object(os, "environ", {}), self.assertRaises(SystemExit) as caught:
            test_support._run_adapter_fixture_process(ready, _DEVICE_MASK, b"target", (), False)
        self.assertEqual(test_support._STALE_PRELOAD_EXIT, caught.exception.code)
        ready.set.assert_not_called()

    def test_spawn_preloads_both_dependencies_unless_disabled(self):
        with patch.object(test_support, "_ADAPTER_PLATFORM", "win32"):
            self.check_imports(_report_preloads, "peft safetensors")
            self.check_imports(_report_preloads, "peft safetensors", preload_peft=True)
            self.check_imports(_report_preloads, "", preload_peft=False)

    def test_opted_out_child_blocks_peft_imports(self):
        self.check_imports(_report_peft_import_blocked, "blocked", preload_peft=False)
        with patch.object(test_support, "_ADAPTER_PLATFORM", "win32"):
            self.check_imports(_report_peft_import_blocked, "blocked", preload_peft=False)

    def test_spawn_fallback_keeps_the_opt_out(self):
        server = Mock()
        server.get_start_method.return_value = "forkserver"
        server.Event.return_value.wait.return_value = False
        process = server.Process.return_value
        process.is_alive.return_value = False
        process.exitcode = test_support._STALE_PRELOAD_EXIT
        with patch.object(test_support, "ensure_adapter_fixture_context", return_value=server):
            self.check_imports(_report_preloads, "", preload_peft=False)
        self.assertEqual((False, True), server.Process.call_args.kwargs["args"][4:])
        process.join.assert_called_once_with(5)

    def test_promotion_targets_import_without_http_stack(self):
        from tests import test_promotion_publication_transaction as publication

        for target in (publication._run_crash, publication._run_recovery_crash, publication._run_observed_scores):
            self.assertEqual("tests.promotion_crash_child", target.__module__)
        with patch.object(test_support, "_ADAPTER_PLATFORM", "win32"):
            self.check_imports(_report_http_imports, "", preload_peft=False)

    def test_all_recovery_crashes_reach_their_exit_points_without_peft(self):
        from tests import test_adapter_checkpoint_transaction as checkpoint
        from tests import test_promotion_publication_transaction as publication

        blocked = Counter()

        def start(target, *args, **options):
            if options.get("preload_peft", True):
                return test_support.start_adapter_fixture_process(target, *args, **options)
            blocked[args[0] if target is publication._run_crash else target.__name__] += 1
            with patch.object(test_support, "_ADAPTER_PLATFORM", "win32"), \
                 patch.object(test_support, "_run_adapter_fixture_process", _run_without_peft):
                return test_support.start_adapter_fixture_process(target, *args, **options)

        # Reuse the transaction assertions, including the bytes restored after each hard exit.
        with patch.object(publication, "start_adapter_fixture_process", start), \
             patch.object(checkpoint, "start_adapter_fixture_process", start):
            publication.PromotionPublicationTransactionTests(
                "test_rollback_crashes_preserve_pre_rollback_bundle_until_commit").debug()
            publication.PromotionPublicationTransactionTests(
                "test_interrupted_recovery_and_terminal_cleanup_are_repeatable").debug()
            checkpoint.AdapterCheckpointTransactionTests(
                "test_interrupted_recovery_resumes_after_each_native_restore_and_terminal_cleanup").debug()
            checkpoint.CheckpointManifestTransactionTests(
                "test_manifest_and_adapter_recovery_remain_repeatable_after_recovery_hard_exit").debug()
        self.assertEqual({"rollback": 5, "_run_recovery_crash": 5,
                          "_crash_recover": 4, "_crash_manifest_recover": 2}, blocked)
