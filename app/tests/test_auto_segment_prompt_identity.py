"""A paused Step 1 run must keep the same Auto quote instructions (#4280)."""
from contextlib import closing, contextmanager, nullcontext, redirect_stdout
import hashlib
import io
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import Mock, patch

from hypothesis import example, given, strategies as st

import core
from default_prompts import load_segment_prompts
from generate_script import LLMGenParams
from routers import script
import three_pass_generate as tp
from tests import hypothesis_profile  # noqa: F401 - install the shared deterministic profile
from tests import test_auto_quote_roles as roles
from tests.refactor_patch_helpers import patch_family
from tests.script_router_family import SCRIPT_ROUTER_FAMILY
from tests.test_recovery_validation_matrix import P1_MARK, SOURCE, _Harness, _config, _factory, _payloads
from tests.three_pass_family import THREE_PASS_FAMILY


# Recorded by the same admission and worker on 5ebb3fde8, before the Auto
# override was part of the settings. The other modes must still match exactly.
BASE_SETTINGS = {
    "auto": "669f7a97382e6a6de4894f0ee391eae9059427b7b6a476fa5e5c1c7a5ce9dc6f",
    "llm": "719f4b9b241715e65c2f52ac766ca1368183186cbae9a6e8caa52a7cd59742a1",
    "lexical": "f22f71eb4b041e62ecf7e2beee31e8f10af0debf7d4ad9ae0dc0ccd95a732542",
    "quotes": "ec18b9734f9b205a7120205423228e84a6a86fa3a28e2a92d0c616d5cf0cb03f",
}
BASE_CUSTOM_AUTO = "e9bd18f08bfc0e0da8043f1502108802292309150778265d5498b5c323f92284"


class _Paused(BaseException):
    pass


def _change_override(extra):
    original = tp.get_auto_segment_prompt
    return patch_family(THREE_PASS_FAMILY, "get_auto_segment_prompt", lambda prompt: original(prompt) + extra)


def _native_command(run, batch):
    source, output = str(run.source), str(run.script_path)
    if not batch:
        return [sys.executable, "-u", tp.__file__, source, "--output", output]
    command = script.build_generate_script_command(source, output_path=output)
    snapshot = run.root / "snapshot.txt"
    snapshot.write_bytes(run.source.read_bytes())
    digest = hashlib.sha256(snapshot.read_bytes()).hexdigest()
    config = tp.load_app_config(run.root / "config.json")
    return [*command, "--batch-source-snapshot", str(snapshot), digest,
            "--batch-config-sha256", tp.get_batch_config_digest(config)]


def _checkpoint_bytes(run):
    path = Path(run.artifact_paths()["checkpoint"])
    return {p: p.read_bytes() for p in path.parent.rglob("*")
            if p.is_file() and p.relative_to(path.parent).as_posix().startswith(path.name)
            and ".lock" not in p.name}


class AutoPromptIdentityTests(unittest.TestCase):
    @given(extra=st.text(min_size=1, max_size=50), custom=st.one_of(st.none(), st.text(max_size=50)))
    @example(extra=" Keep quoted thoughts spoken.", custom=None)
    @example(extra="\n", custom="My segmentation prompt.")
    def test_only_auto_binds_the_override(self, extra, custom):
        for mode in BASE_SETTINGS:
            params = LLMGenParams(segmentation=mode, segment_system_prompt=custom)
            before = tp.three_pass_fingerprint(SOURCE, "m", 3000, params)
            with _change_override(extra):
                after = tp.three_pass_fingerprint(SOURCE, "m", 3000, params)
            self.assertEqual(mode == "auto", before["settings_sha256"] != after["settings_sha256"], mode)
            with tempfile.TemporaryDirectory() as directory:
                output = str(Path(directory) / "book.json")
                tp._save_three_pass_checkpoint(output, before, "segment", [], 0, [], [])
                if mode == "auto":
                    with self.assertRaisesRegex(RuntimeError, "Auto"):
                        tp._load_three_pass_checkpoint(output, after, receipt=None)
                else:
                    self.assertIsNotNone(tp._load_three_pass_checkpoint(output, after, receipt=None))

    @contextmanager
    def paused_run(self, mode, *, custom=False, legacy=False, via="http"):
        config = _config(custom_prompts=custom, custom_chunk=500)
        config["generation"]["three_pass_segmentation"] = mode
        config["generation"]["cast_list_incremental"] = False      # As it was when the hashes were recorded.
        first = roles.SOURCE if mode == "auto" else SOURCE
        source = first + "\n\n" + SOURCE + " " + SOURCE
        with closing(_Harness({}, config=config, source_text=source)) as run, \
                patch.object(tp, "ensure_ideal_settings", return_value=(False, {"context_length": 32768}, "fixture")):
            save = tp._save_three_pass_checkpoint

            def pause_after_save(*args, **kwargs):
                save(*args, **kwargs)
                raise _Paused

            payloads = dict(_payloads(), segment_by_source={roles.SOURCE: roles.TRUTH})
            client = _factory(payloads)()
            create = client.chat.completions.create = Mock(wraps=client.chat.completions.create)
            # Simulate the old writer only until the first save. Verify the
            # resulting hash against the real base worker below.
            with (patch_family(THREE_PASS_FAMILY, "get_auto_segment_prompt_fields", return_value={})
                  if legacy else nullcontext()):
                if via == "http":
                    command, _, _, receipt = run.admit()
                    self.assertEqual(2, receipt["chunk_count"])
                else:
                    run.script_path = run.root / "output.json"
                    command = _native_command(run, via == "batch")
                    receipt = None
                with patch_family(THREE_PASS_FAMILY, "_save_three_pass_checkpoint", pause_after_save), \
                        self.assertRaises(_Paused):
                    run.worker(command, lambda *_args: client)
            saved = tp.load_generation_delta_checkpoint(run.artifact_paths()["checkpoint"])
            self.assertEqual(("segment", 1), (saved["stage"], saved["chunks_done"]))
            if receipt is not None:
                self.assertEqual(receipt["fingerprint"], saved["fingerprint"])
            if mode == "auto":
                base = P1_MARK if custom else load_segment_prompts()[0]
                self.assertEqual(tp.get_auto_segment_prompt(base), create.call_args.kwargs["messages"][0]["content"])
                self.assertEqual(roles.TRUTH, saved["segmented"])
            if mode != "auto" or legacy:
                self.assertNotIn("auto_segment_prompt_sha256", saved["fingerprint"])
                self.assertEqual(BASE_CUSTOM_AUTO if custom else BASE_SETTINGS[mode], saved["fingerprint"]["settings_sha256"])

            if receipt is None:
                yield run, command
                return
            run.states["script"]["running"] = True
            with patch_family(SCRIPT_ROUTER_FAMILY, "_cancel_task", return_value={"status": "cancelled"}):
                response = run.api("post", "/api/generate_script/cancel", {})
            self.assertEqual(200, response.status_code, response.text)
            run.states["script"]["running"] = False
            core._task_claims.pop("script", None)
            yield run

    def assert_worker_refused(self, run, command, advice):
        before = run.snapshot(), _checkpoint_bytes(run)
        calls = []
        payloads = dict(_payloads(), segment_by_source={roles.SOURCE: roles.TRUTH})
        with patch.object(tp, "ensure_ideal_settings", wraps=tp.ensure_ideal_settings) as setup:
            code = run.worker(command, _factory(payloads, calls=calls))
        self.assertNotEqual(0, code)
        self.assertIn("Auto", str(code))
        self.assertIn(advice, str(code))
        self.assertEqual([], calls)
        setup.assert_not_called()
        self.assertEqual(before, (run.snapshot(), _checkpoint_bytes(run)))

    def test_retry_worker_rechecks_auto_after_admission(self):
        for custom in (False, True):
            with self.subTest(custom=custom), self.paused_run("auto", custom=custom) as run:
                command = self.admit_retry(run)
                with _change_override(" New quote rules."):
                    self.assert_worker_refused(run, command, "Start over")
                self.assert_worker_resumed(run, command)

    def test_native_workers_preserve_auto_progress_on_changed_or_unversioned_override(self):
        for via in ("cli", "batch"):
            for custom in (False, True):
                for legacy in (False, True):
                    with self.subTest(via=via, custom=custom, legacy=legacy), \
                            self.paused_run("auto", via=via, custom=custom, legacy=legacy) as (run, command), \
                            (nullcontext() if legacy else _change_override(" New quote rules.")):
                        self.assert_worker_refused(run, command, "move or delete output.json.threepass_checkpoint.json")

    def test_native_workers_resume_unchanged_auto_and_other_modes_after_override_change(self):
        for via in ("cli", "batch"):
            for mode in BASE_SETTINGS:
                with self.subTest(via=via, mode=mode), self.paused_run(mode, via=via) as (run, command), \
                        (nullcontext() if mode == "auto" else _change_override(" New quote rules.")):
                    self.assert_worker_resumed(run, command)

    def assert_refused(self, run):
        before = run.snapshot()
        for method, route in (("get", "recovery"), ("post", "retry")):
            response = run.api(method, "/api/generate_script/" + route, {})
            self.assertEqual(409, response.status_code, response.text)
            self.assertIn("checkpoint was preserved", response.json()["detail"])
            self.assertEqual(before, run.snapshot())
            self.assertEqual(1, len(run.scheduled))

    def admit_retry(self, run):
        before = _checkpoint_bytes(run)
        response = run.api("post", "/api/generate_script/retry", {})
        self.assertEqual(200, response.status_code, response.text)
        self.assertEqual("resuming", response.json()["status"])
        self.assertEqual(2, len(run.scheduled))
        self.assertEqual(before, _checkpoint_bytes(run))
        return run.scheduled[-1][4]

    def assert_worker_resumed(self, run, command):
        saved = tp.load_generation_delta_checkpoint(run.artifact_paths()["checkpoint"])
        with redirect_stdout(io.StringIO()) as log:
            self.assertEqual(0, run.worker(command, _factory(_payloads())))
        self.assertIn("1/2 chunks already split", log.getvalue())
        final = tp.load_generation_delta_checkpoint(run.artifact_paths()["checkpoint"])
        self.assertEqual(("done", 2), (final["stage"], final["chunks_done"]))
        self.assertEqual(saved["segmented"], final["segmented"][:len(saved["segmented"])])

    def test_auto_refuses_changed_override_and_resumes_when_restored(self):
        for custom in (False, True):
            with self.subTest(custom=custom), self.paused_run("auto", custom=custom) as run:
                with _change_override(" New quote instructions."):
                    self.assert_refused(run)
                self.assert_worker_resumed(run, self.admit_retry(run))

    def test_pre_4280_auto_checkpoint_refuses_instead_of_resuming(self):
        with self.paused_run("auto", legacy=True) as run:
            self.assert_refused(run)

    def test_other_modes_resume_with_their_original_identity_after_an_auto_change(self):
        for mode in ("llm", "lexical", "quotes"):
            with self.subTest(mode=mode), self.paused_run(mode) as run, _change_override(" Changed."):
                self.assert_worker_resumed(run, self.admit_retry(run))
