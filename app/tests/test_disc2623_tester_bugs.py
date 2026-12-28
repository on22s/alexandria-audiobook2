"""Regression tests for Discussion #2623 tester-reported bugs 1 through 6."""
import asyncio
import contextlib
import json
import os
import subprocess
import tempfile
import threading
import time
import unittest
import wave
from pathlib import Path
from unittest.mock import Mock, patch

from fastapi import BackgroundTasks, HTTPException
from fastapi.testclient import TestClient

import app as app_module
import core
import generate_personas as personas
import elinalise_advanced_personas
import routers.script as script_router
import routers.voice_library as vl_router
import routers.voices as voices_router
from tests.refactor_patch_helpers import patch_family
from tests.voice_route_family import VOICE_ROUTE_MODULES
from book_state_transaction import apply_book_input_selection
from script_recovery_guard import RECOVERY_CAST_INVALIDATED
from script_selection_binding import capture_generation_selection
from tests.test_support import HANG_SECONDS
from three_pass_generate import three_pass_checkpoint_path, three_pass_manifest_path
from tts import TTSEngine, UnsupportedVoiceBackendError
from tests.refactor_patch_helpers import patch_family
from tests.script_router_family import SCRIPT_ROUTER_FAMILY
from tests.frontend_source import build_frontend_js_dir


def _write_silence_wav(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as handle:
        handle.setparams((1, 2, 24000, 0, "NONE", "not compressed"))
        handle.writeframes(b"\x00\x00" * 2400)


class Bug1CompletedOtherSelectionCheckpointTests(unittest.TestCase):
    """Bug 1: Generate Annotated Script on a newly uploaded text after a prior
    completed generation must start cleanly instead of returning 409."""

    def _make_fixture(self, tmp: str, *, checkpoint: dict, manifest: dict,
                      record_selection: bool = True):
        root = Path(tmp)
        uploads = root / "uploads"
        uploads.mkdir()
        book_a = uploads / "book_a.txt"
        book_b = uploads / "book_b.txt"
        book_a.write_text('Alice said, "Hello."\n', encoding="utf-8")
        book_b.write_text('Bob said, "Good morning."\n', encoding="utf-8")
        script_path = root / "annotated_script.json"
        script_path.write_text(
            json.dumps([{"speaker": "ALICE", "text": "Hello."}]),
            encoding="utf-8",
        )
        apply_book_input_selection(str(root), str(book_a), "book_a")
        sel_a = capture_generation_selection(str(root), str(book_a))
        state_path = root / "state.json"
        state = json.loads(state_path.read_text(encoding="utf-8"))
        if record_selection:
            state["script_generation_selection"] = sel_a
        state_path.write_text(json.dumps(state), encoding="utf-8")
        Path(three_pass_checkpoint_path(str(script_path))).write_text(
            json.dumps(checkpoint), encoding="utf-8"
        )
        Path(three_pass_manifest_path(str(script_path))).write_text(
            json.dumps(manifest), encoding="utf-8"
        )
        # Upload / select the new book B.
        apply_book_input_selection(str(root), str(book_b), "book_b")
        return root, uploads, script_path, book_b

    def test_fresh_upload_starts_over_completed_prior_book_checkpoint(self):
        with tempfile.TemporaryDirectory() as tmp:
            root, uploads, script_path, book_b = self._make_fixture(
                tmp,
                checkpoint={"stage": "done", "failed": None, "segmented": [], "named": [], "annotated": []},
                manifest={"status": "complete", "diagnostic_failures": []},
            )
            result = self._start_and_wait(
                root, uploads, script_path, book_b,
                start_over=False, run_background=False,
            )
            self.assertEqual(result.get("status"), "started")
            # The prior completed checkpoint must be replaced by fresh initial artifacts.
            new_cp = json.loads(Path(three_pass_checkpoint_path(str(script_path))).read_text(encoding="utf-8"))
            self.assertNotEqual(new_cp.get("stage"), "done")

    def test_incomplete_prior_book_checkpoint_still_refuses_with_409(self):
        with tempfile.TemporaryDirectory() as tmp:
            root, uploads, script_path, book_b = self._make_fixture(
                tmp,
                checkpoint={"stage": "segment", "failed": {"pass": "segment", "chunk": 1}, "segmented": [], "named": [], "annotated": []},
                manifest={"status": "incomplete", "failed_pass": "segment", "failed_chunk": 1, "diagnostic_failures": []},
            )
            with patch_family(SCRIPT_ROUTER_FAMILY, "DATA_DIR", str(root)), \
                 patch_family(SCRIPT_ROUTER_FAMILY, "SCRIPT_PATH", str(script_path)), \
                 patch_family(SCRIPT_ROUTER_FAMILY, "UPLOADS_DIR", str(uploads)), \
                 patch_family(SCRIPT_ROUTER_FAMILY, "CONFIG_PATH", str(root / "config.json")), \
                 patch.object(core, "DATA_DIR", str(root)), \
                 patch_family(SCRIPT_ROUTER_FAMILY, "load_app_config", return_value={"llm_mode": "manual"}), \
                 patch_family(SCRIPT_ROUTER_FAMILY, "get_active_llm_config", return_value={"model_name": "manual", "base_url": ""}), \
                 patch_family(SCRIPT_ROUTER_FAMILY, "three_pass_refusal", return_value=None):
                with self.assertRaises(HTTPException) as ctx:
                    script_router.start_script_generation(
                        background_tasks=Mock(),
                        input_file=str(book_b),
                        request=script_router.GenerateScriptRequest(start_over=False),
                    )
            self.assertEqual(ctx.exception.status_code, 409)
            self.assertIn("Start over discards the saved progress", ctx.exception.detail)
            self.assertIn("discard_confirmation", ctx.exception.data)

    def test_legacy_checkpoint_without_selection_still_refuses_with_409(self):
        with tempfile.TemporaryDirectory() as tmp:
            root, uploads, script_path, book_b = self._make_fixture(
                tmp,
                checkpoint={"stage": "done", "failed": None, "segmented": [], "named": [], "annotated": []},
                manifest={"status": "complete", "diagnostic_failures": []},
                record_selection=False,
            )
            with patch_family(SCRIPT_ROUTER_FAMILY, "DATA_DIR", str(root)), \
                 patch_family(SCRIPT_ROUTER_FAMILY, "SCRIPT_PATH", str(script_path)), \
                 patch_family(SCRIPT_ROUTER_FAMILY, "UPLOADS_DIR", str(uploads)), \
                 patch_family(SCRIPT_ROUTER_FAMILY, "CONFIG_PATH", str(root / "config.json")), \
                 patch.object(core, "DATA_DIR", str(root)), \
                 patch_family(SCRIPT_ROUTER_FAMILY, "load_app_config", return_value={"llm_mode": "manual"}), \
                 patch_family(SCRIPT_ROUTER_FAMILY, "get_active_llm_config", return_value={"model_name": "manual", "base_url": ""}), \
                 patch_family(SCRIPT_ROUTER_FAMILY, "three_pass_refusal", return_value=None):
                with self.assertRaises(HTTPException) as ctx:
                    script_router.start_script_generation(
                        background_tasks=Mock(),
                        input_file=str(book_b),
                        request=script_router.GenerateScriptRequest(start_over=False),
                    )
            self.assertEqual(ctx.exception.status_code, 409)

    def test_publishing_prior_book_checkpoint_still_refuses_with_409(self):
        with tempfile.TemporaryDirectory() as tmp:
            root, uploads, script_path, book_b = self._make_fixture(
                tmp,
                checkpoint={"stage": "done", "failed": None, "segmented": [], "named": [], "annotated": []},
                manifest={"status": "publishing", "diagnostic_failures": []},
            )
            with patch_family(SCRIPT_ROUTER_FAMILY, "DATA_DIR", str(root)), \
                 patch_family(SCRIPT_ROUTER_FAMILY, "SCRIPT_PATH", str(script_path)), \
                 patch_family(SCRIPT_ROUTER_FAMILY, "UPLOADS_DIR", str(uploads)), \
                 patch_family(SCRIPT_ROUTER_FAMILY, "CONFIG_PATH", str(root / "config.json")), \
                 patch.object(core, "DATA_DIR", str(root)), \
                 patch_family(SCRIPT_ROUTER_FAMILY, "load_app_config", return_value={"llm_mode": "manual"}), \
                 patch_family(SCRIPT_ROUTER_FAMILY, "get_active_llm_config", return_value={"model_name": "manual", "base_url": ""}), \
                 patch_family(SCRIPT_ROUTER_FAMILY, "three_pass_refusal", return_value=None):
                with self.assertRaises(HTTPException) as ctx:
                    script_router.start_script_generation(
                        background_tasks=Mock(),
                        input_file=str(book_b),
                        request=script_router.GenerateScriptRequest(start_over=False),
                    )
            self.assertEqual(ctx.exception.status_code, 409)

    def _assert_start_refuses_409(self, root, uploads, script_path, book_b, *, extra_patches=()):
        patches = [
            patch_family(SCRIPT_ROUTER_FAMILY, "DATA_DIR", str(root)),
            patch_family(SCRIPT_ROUTER_FAMILY, "SCRIPT_PATH", str(script_path)),
            patch_family(SCRIPT_ROUTER_FAMILY, "UPLOADS_DIR", str(uploads)),
            patch_family(SCRIPT_ROUTER_FAMILY, "CONFIG_PATH", str(root / "config.json")),
            patch.object(core, "DATA_DIR", str(root)),
            patch_family(SCRIPT_ROUTER_FAMILY, "load_app_config", return_value={"llm_mode": "manual"}),
            patch_family(SCRIPT_ROUTER_FAMILY, "get_active_llm_config", return_value={"model_name": "manual", "base_url": ""}),
            patch_family(SCRIPT_ROUTER_FAMILY, "three_pass_refusal", return_value=None),
            *extra_patches,
        ]
        with patch_family(SCRIPT_ROUTER_FAMILY, "run_process") as run_proc:
            for p in patches:
                p.__enter__()
            try:
                with self.assertRaises(HTTPException) as ctx:
                    script_router.start_script_generation(
                        background_tasks=Mock(),
                        input_file=str(book_b),
                        request=script_router.GenerateScriptRequest(start_over=False),
                    )
            finally:
                for p in reversed(patches):
                    p.__exit__(None, None, None)
            run_proc.assert_not_called()
        self.assertEqual(ctx.exception.status_code, 409)

    def test_done_checkpoint_with_failed_flag_still_refuses_with_409(self):
        with tempfile.TemporaryDirectory() as tmp:
            root, uploads, script_path, book_b = self._make_fixture(
                tmp,
                checkpoint={"stage": "done", "failed": {"pass": "annotate"}, "segmented": [], "named": [], "annotated": []},
                manifest={"status": "complete", "diagnostic_failures": []},
            )
            self._assert_start_refuses_409(root, uploads, script_path, book_b)

    def test_done_checkpoint_with_diagnostic_failures_still_refuses_with_409(self):
        with tempfile.TemporaryDirectory() as tmp:
            root, uploads, script_path, book_b = self._make_fixture(
                tmp,
                checkpoint={"stage": "done", "failed": None, "segmented": [], "named": [], "annotated": []},
                manifest={"status": "complete", "diagnostic_failures": [{"pass": "annotate", "chunk": 0}]},
            )
            self._assert_start_refuses_409(root, uploads, script_path, book_b)

    def test_done_checkpoint_with_recovery_manifest_still_refuses_with_409(self):
        with tempfile.TemporaryDirectory() as tmp:
            root, uploads, script_path, book_b = self._make_fixture(
                tmp,
                checkpoint={"stage": "done", "failed": None, "segmented": [], "named": [], "annotated": []},
                manifest={"status": "complete", "diagnostic_failures": []},
            )
            self._assert_start_refuses_409(
                root, uploads, script_path, book_b,
                extra_patches=[patch_family(SCRIPT_ROUTER_FAMILY, "get_script_recovery_manifest",
                                            return_value={"status": "incomplete"})],
            )

    def test_non_done_stage_with_complete_manifest_still_refuses_with_409(self):
        # "annotate" sorts before "done" and "segment" after it, so an
        # ordering comparison cannot stand in for the exact stage match.
        for stage in ("annotate", "segment"):
            with self.subTest(stage=stage), tempfile.TemporaryDirectory() as tmp:
                root, uploads, script_path, book_b = self._make_fixture(
                    tmp,
                    checkpoint={"stage": stage, "failed": None, "segmented": [], "named": [], "annotated": []},
                    manifest={"status": "complete", "diagnostic_failures": []},
                )
                self._assert_start_refuses_409(root, uploads, script_path, book_b)

    def test_non_dict_state_is_never_a_completed_other_selection(self):
        with tempfile.TemporaryDirectory() as tmp:
            root, _uploads, script_path, book_b = self._make_fixture(
                tmp,
                checkpoint={"stage": "done", "failed": None, "segmented": [], "named": [], "annotated": []},
                manifest={"status": "complete", "diagnostic_failures": []},
            )
            state = json.loads((root / "state.json").read_text(encoding="utf-8"))
            with patch_family(SCRIPT_ROUTER_FAMILY, "DATA_DIR", str(root)), \
                 patch_family(SCRIPT_ROUTER_FAMILY, "SCRIPT_PATH", str(script_path)), \
                 patch_family(SCRIPT_ROUTER_FAMILY, "get_script_recovery_manifest", return_value=None):
                # Control: the same checkpoint with a dict state is discardable.
                self.assertTrue(script_router._is_completed_other_selection_checkpoint(state, str(book_b)))
                self.assertFalse(script_router._is_completed_other_selection_checkpoint([state], str(book_b)))

    def test_same_book_completed_checkpoint_is_not_discarded(self):
        with tempfile.TemporaryDirectory() as tmp:
            root, _uploads, script_path, book_b = self._make_fixture(
                tmp,
                checkpoint={"stage": "done", "failed": None, "segmented": [], "named": [], "annotated": []},
                manifest={"status": "complete", "diagnostic_failures": []},
            )
            state_path = root / "state.json"
            state = json.loads(state_path.read_text(encoding="utf-8"))
            state["script_generation_selection"] = capture_generation_selection(str(root), str(book_b))
            state_path.write_text(json.dumps(state), encoding="utf-8")
            with patch_family(SCRIPT_ROUTER_FAMILY, "DATA_DIR", str(root)), \
                 patch_family(SCRIPT_ROUTER_FAMILY, "SCRIPT_PATH", str(script_path)):
                self.assertFalse(script_router._is_completed_other_selection_checkpoint(state, str(book_b)))

    def test_unreadable_checkpoint_with_other_selection_refuses_with_409_and_keeps_file(self):
        with tempfile.TemporaryDirectory() as tmp:
            root, uploads, script_path, book_b = self._make_fixture(
                tmp,
                checkpoint={"stage": "done", "failed": None, "segmented": [], "named": [], "annotated": []},
                manifest={"status": "complete", "diagnostic_failures": []},
            )
            cp_path = Path(three_pass_checkpoint_path(str(script_path)))
            corrupt_bytes = b"{corrupt checkpoint json"
            cp_path.write_bytes(corrupt_bytes)
            self._assert_start_refuses_409(root, uploads, script_path, book_b)
            self.assertEqual(cp_path.read_bytes(), corrupt_bytes)

    def test_retry_with_completed_other_selection_checkpoint_does_not_discard(self):
        with tempfile.TemporaryDirectory() as tmp:
            root, uploads, script_path, book_b = self._make_fixture(
                tmp,
                checkpoint={"stage": "done", "failed": None, "segmented": [], "named": [], "annotated": []},
                manifest={"status": "complete", "diagnostic_failures": []},
            )
            cp_path = Path(three_pass_checkpoint_path(str(script_path)))
            before_bytes = cp_path.read_bytes()
            with patch_family(SCRIPT_ROUTER_FAMILY, "DATA_DIR", str(root)), \
                 patch_family(SCRIPT_ROUTER_FAMILY, "SCRIPT_PATH", str(script_path)), \
                 patch_family(SCRIPT_ROUTER_FAMILY, "UPLOADS_DIR", str(uploads)), \
                 patch_family(SCRIPT_ROUTER_FAMILY, "CONFIG_PATH", str(root / "config.json")), \
                 patch.object(core, "DATA_DIR", str(root)), \
                 patch_family(SCRIPT_ROUTER_FAMILY, "load_app_config", return_value={"llm_mode": "manual"}), \
                 patch_family(SCRIPT_ROUTER_FAMILY, "get_active_llm_config", return_value={"model_name": "manual", "base_url": ""}), \
                 patch_family(SCRIPT_ROUTER_FAMILY, "three_pass_refusal", return_value=None), \
                 patch_family(SCRIPT_ROUTER_FAMILY, "run_process") as run_proc, \
                 patch_family(
                     SCRIPT_ROUTER_FAMILY,
                     "_is_completed_other_selection_checkpoint",
                     wraps=script_router._is_completed_other_selection_checkpoint,
                 ) as auto_discard_check:
                with self.assertRaises(HTTPException) as ctx:
                    script_router.start_script_generation(
                        background_tasks=Mock(),
                        input_file=str(book_b),
                        request=script_router.GenerateScriptRequest(start_over=False),
                        require_recovery=True,
                    )
            self.assertEqual(ctx.exception.status_code, 409)
            run_proc.assert_not_called()
            auto_discard_check.assert_not_called()
            self.assertEqual(cp_path.read_bytes(), before_bytes)

    def test_auto_discard_clears_recovery_cast_invalidated_flag(self):
        with tempfile.TemporaryDirectory() as tmp:
            root, uploads, script_path, book_b = self._make_fixture(
                tmp,
                checkpoint={"stage": "done", "failed": None, "segmented": [], "named": [], "annotated": []},
                manifest={"status": "complete", "diagnostic_failures": []},
            )
            state_path = root / "state.json"
            state = json.loads(state_path.read_text(encoding="utf-8"))
            state[RECOVERY_CAST_INVALIDATED] = True
            state_path.write_text(json.dumps(state), encoding="utf-8")
            result = self._start_and_wait(
                root, uploads, script_path, book_b,
                start_over=False, run_background=False,
            )
            self.assertEqual(result.get("status"), "started")
            updated_state = json.loads(state_path.read_text(encoding="utf-8"))
            self.assertNotIn(RECOVERY_CAST_INVALIDATED, updated_state)

    def _start_and_wait(self, root, uploads, script_path, book_b, *,
                        start_over, run_background=True, wait_timeout=HANG_SECONDS):
        started_event = threading.Event()

        def fake_run_process(*_args, **_kwargs):
            started_event.set()
            return 0

        with patch_family(SCRIPT_ROUTER_FAMILY, "DATA_DIR", str(root)), \
             patch_family(SCRIPT_ROUTER_FAMILY, "SCRIPT_PATH", str(script_path)), \
             patch_family(SCRIPT_ROUTER_FAMILY, "UPLOADS_DIR", str(uploads)), \
             patch_family(SCRIPT_ROUTER_FAMILY, "CONFIG_PATH", str(root / "config.json")), \
             patch.object(core, "DATA_DIR", str(root)), \
             patch_family(SCRIPT_ROUTER_FAMILY, "load_app_config", return_value={"llm_mode": "manual"}), \
             patch_family(SCRIPT_ROUTER_FAMILY, "get_active_llm_config", return_value={"model_name": "manual", "base_url": ""}), \
             patch_family(SCRIPT_ROUTER_FAMILY, "three_pass_refusal", return_value=None), \
             patch_family(SCRIPT_ROUTER_FAMILY, "run_process", side_effect=fake_run_process) as run_proc:
            # Start over and auto-discard run their worker in a thread; a plain
            # start queues it on the request's background tasks, so run those
            # only when requested.
            background = BackgroundTasks() if run_background else Mock()
            result = script_router.start_script_generation(
                background_tasks=background,
                input_file=str(book_b),
                request=script_router.GenerateScriptRequest(start_over=start_over),
            )
            if run_background:
                asyncio.run(background())
            self.assertTrue(
                started_event.wait(timeout=wait_timeout),
                "start_over worker did not invoke run_process",
            )
            deadline = time.monotonic() + wait_timeout
            while core.is_task_running("script", core.process_state) or "script" in core._task_claims:
                if time.monotonic() >= deadline:
                    self.fail("script worker did not finish and release its claim before timeout")
                time.sleep(0.01)
            run_proc.assert_called_once()
        return result

    def test_start_and_wait_fails_on_timeout(self):
        with tempfile.TemporaryDirectory() as tmp:
            root, uploads, script_path, book_b = self._make_fixture(
                tmp,
                checkpoint={"stage": "done", "failed": None, "segmented": [], "named": [], "annotated": []},
                manifest={"status": "complete", "diagnostic_failures": []},
            )
            with self.subTest(case="worker_never_starts"):
                with patch_family(
                    SCRIPT_ROUTER_FAMILY, "start_script_generation", return_value={"status": "started"}
                ):
                    with self.assertRaisesRegex(AssertionError, "did not invoke run_process"):
                        self._start_and_wait(
                            root, uploads, script_path, book_b,
                            start_over=False, run_background=False, wait_timeout=0.05,
                        )
            with self.subTest(case="worker_never_finishes"):
                def start_without_release(**_kwargs):
                    script_router.run_process(["noop"], "script")
                    return {"status": "started"}

                with patch_family(
                    SCRIPT_ROUTER_FAMILY, "start_script_generation", side_effect=start_without_release
                ), patch.object(core, "is_task_running", return_value=True):
                    with self.assertRaisesRegex(AssertionError, "did not finish and release its claim"):
                        self._start_and_wait(
                            root, uploads, script_path, book_b,
                            start_over=False, run_background=False, wait_timeout=0.05,
                        )

    def test_start_without_checkpoint_clears_recovery_cast_invalidated_flag(self):
        # No checkpoint and no explicit discard: a fresh run still sets a new
        # cast baseline, so the stale-recovery flag must go.
        with tempfile.TemporaryDirectory() as tmp:
            root, uploads, script_path, book_b = self._make_fixture(
                tmp,
                checkpoint={"stage": "done", "failed": None, "segmented": [], "named": [], "annotated": []},
                manifest={"status": "complete", "diagnostic_failures": []},
            )
            os.remove(three_pass_checkpoint_path(str(script_path)))
            state_path = root / "state.json"
            state = json.loads(state_path.read_text(encoding="utf-8"))
            state[RECOVERY_CAST_INVALIDATED] = True
            state_path.write_text(json.dumps(state), encoding="utf-8")
            result = self._start_and_wait(root, uploads, script_path, book_b, start_over=False)
            self.assertEqual(result.get("status"), "started")
            self.assertNotIn(RECOVERY_CAST_INVALIDATED, json.loads(state_path.read_text(encoding="utf-8")))

    def test_start_over_ignores_changed_script_base_of_discarded_checkpoint(self):
        # Start over discards the checkpoint, so a script edited since that
        # checkpoint began must not refuse the new run.
        with tempfile.TemporaryDirectory() as tmp:
            root, uploads, script_path, book_b = self._make_fixture(
                tmp,
                checkpoint={"stage": "annotate", "failed": None, "segmented": [], "named": [], "annotated": []},
                manifest={"status": "incomplete", "diagnostic_failures": []},
            )
            state_path = root / "state.json"
            state = json.loads(state_path.read_text(encoding="utf-8"))
            state["script_generation_base_sha256"] = "0" * 64
            state_path.write_text(json.dumps(state), encoding="utf-8")
            result = self._start_and_wait(root, uploads, script_path, book_b, start_over=True)
            self.assertEqual(result.get("status"), "started")

    def test_start_over_ignores_edited_publication_of_discarded_checkpoint(self):
        # Explicit discard (both Start over and auto-discard of a completed
        # prior-book run) must skip _refuse_checkpoint_replay_over_edited_publication.
        # Leave script_generation_base_sha256 unset so only the publication-replay
        # guard at `not explicit_discard` is exercised.
        cases = (
            ("explicit_start_over", "annotate", True),
            ("auto_discard_completed_other_book", "done", False),
        )
        for label, stage, start_over in cases:
            with self.subTest(case=label), tempfile.TemporaryDirectory() as tmp:
                root, uploads, script_path, book_b = self._make_fixture(
                    tmp,
                    checkpoint={"stage": stage, "failed": None, "segmented": [], "named": [], "annotated": []},
                    manifest={
                        "status": "complete",
                        "diagnostic_failures": [],
                        "publication": {"script_sha256": "0" * 64},
                    },
                )
                try:
                    result = self._start_and_wait(
                        root, uploads, script_path, book_b,
                        start_over=start_over, run_background=False,
                    )
                except HTTPException as exc:
                    self.fail(
                        f"{label} must skip the edited-publication replay check "
                        f"(got {exc.status_code}: {exc.detail})"
                    )
                self.assertEqual(result.get("status"), "started")


class Bug2StableSeedRepairAfterAutosaveTests(unittest.TestCase):
    """Bug 2: Auto-saving default voice configs on Voices load must keep
    _voiceCardsRevision and the seed-repair banner in sync so Apply stable seeds succeeds."""

    def test_voice_save_returns_updated_seed_changes(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            script_path = root / "annotated_script.json"
            voice_path = root / "voice_config.json"
            script_path.write_text(json.dumps([{"speaker": "NARRATOR", "text": "Once upon a time."}]), encoding="utf-8")
            voice_path.write_text(json.dumps({"OLD_CHAR": {"type": "custom", "voice": "Ryan", "seed": -1}}), encoding="utf-8")
            with patch_family(VOICE_ROUTE_MODULES, "VOICE_CONFIG_PATH", str(voice_path)), \
                 patch_family(VOICE_ROUTE_MODULES, "SCRIPT_PATH", str(script_path)), \
                 patch.object(core, "DATA_DIR", str(root)), \
                 patch.object(core, "VOICE_CONFIG_PATH", str(voice_path)), \
                 patch.object(core, "SCRIPT_PATH", str(script_path)):
                client = TestClient(app_module.app)
                snap = client.get("/api/voice_config/snapshot").json()
                self.assertEqual([c["name"] for c in snap["seed_changes"]], ["OLD_CHAR"])
                resp = client.post(
                    "/api/voice_config/save",
                    json={
                        "revision": snap["revision"],
                        "book_token": snap["book_token"],
                        "voices": {"NARRATOR": {"type": "custom", "voice": "Aiden", "seed": "-1"}},
                    },
                )
                self.assertEqual(resp.status_code, 200, resp.text)
                body = resp.json()
                self.assertIn("seed_changes", body)
                names = {c["name"] for c in body["seed_changes"]}
                self.assertEqual(names, {"OLD_CHAR", "NARRATOR"})
                # The JS treats a reply without the token as an unconfirmed save.
                self.assertEqual(body["status"], "saved")
                self.assertEqual(body["book_token"], snap["book_token"])

    def test_apply_stable_seeds_succeeds_after_autosave_advances_revision_js(self):
        js_path = (build_frontend_js_dir() / 'app-core.js')
        harness = r"""
const fs = require('fs'), vm = require('vm'), assert = require('assert');
const src = fs.readFileSync(process.argv[1], 'utf8');
const r1 = 'a'.repeat(64), r2 = 'b'.repeat(64), tok = 'c'.repeat(64);
const initialSeeds = [{name: 'OLD_CHAR', seed: 12345}];
const updatedSeeds = [{name: 'OLD_CHAR', seed: 12345}, {name: 'NARRATOR', seed: 67890}];
const native = {
  book_token: tok, book_identity_token: 'id1', revision: r1, book_id: 'book2',
  voices: [{name: 'NARRATOR', line_count: 1, config: {}}],
  seed_changes: initialSeeds
};
const posts = [], toasts = [];
let bannerHtml = '';
const existingBanner = {
  get outerHTML() { return bannerHtml; },
  set outerHTML(v) { bannerHtml = v; },
  remove() { bannerHtml = ''; }
};
const container = {
  _html: '',
  get innerHTML() { return this._html; },
  set innerHTML(v) { this._html = v; bannerHtml = v; },
  querySelector(sel) { return sel === '[data-voice-seed-repair="1"]' && bannerHtml ? existingBanner : null; },
  insertAdjacentHTML(_pos, html) { bannerHtml = html; }
};
let queuedWrite = null;
const ctx = {
  window: null, console, performance: {now: () => 0},
  localStorage: {getItem: () => null, setItem: () => {}, removeItem: () => {}},
  document: {getElementById: id => id === 'voices-list' ? container : null},
  currentBookFilename: 'book2.json', _bookSelectionEpoch: 1,
  _voiceResourcesRefreshedAt: -Infinity, _voiceRecoveryDrafts: [],
  _voiceSaveSnapshot: null, _voiceCardsRevision: null, _voiceCardsBookToken: null,
  _voiceDraftRecord: null, _voiceDraftStorageError: false, _voiceStatusClearTimer: null,
  clearTimeout: () => {},
  createSerializedSaveQueue: opts => {
    queuedWrite = opts.write;
    return {isDirty: () => false, getRevision: () => 0};
  },
  removeVoiceDraftRecord: () => {}, saveVoiceDraftRecord: () => {},
  escapeHtml: s => String(s),
  t: (k, e, v = {}) => Object.keys(v).reduce((s, n) => s.split('{' + n + '}').join(String(v[n])), String(e)),
  formatUiSafetyText: (k, e, v = {}) => Object.keys(v).reduce((s, n) => s.split('{' + n + '}').join(String(v[n])), String(e)),
  tSafety: (k, e, v = {}) => ({primary: e, secondary: null}),
  uiMessageMarkup: (k, e) => e,
  showToast: (m, kind) => toasts.push({m, kind}),
  renderVoiceDrafts: () => {}, ensureVoiceRosterCache: () => {},
  getVoiceListFocusSnapshot: () => null, getVoicePanelSnapshot: () => null,
  restoreVoicePanels: () => {}, restoreVoiceListFocus: () => {},
  getStateVoiceCardsMarkup: v => v.map(() => '<article>card</article>').join(''),
  refreshVoicesScope: () => {}, updateNarratorPreviewFields: () => {},
  loadCastLibrary: async () => {}, renderReadyCount: () => {}, onToggleHideReady: () => {},
  createVoiceCard: () => '<article>card</article>',
  flushVoiceSaves: async () => {},
  saveVoicesDebounced: () => {},
  API: {
    get: async url => url === '/api/voice_config/snapshot' ? native : [],
    post: async (url, data) => {
      posts.push({url, data});
      if (url === '/api/voice_config/save') {
        return {status: 'saved', revision: r2, book_token: tok, seed_changes: updatedSeeds};
      }
      if (url === '/api/voice_config/seed_unseeded') {
        return {status: 'saved', changes: updatedSeeds, backup: 'voice_config.json.bak-1'};
      }
      throw new Error('Unexpected POST ' + url);
    }
  }
};
ctx.window = ctx;
vm.createContext(ctx);
vm.runInContext(src.slice(src.indexOf('function showActionError('), src.indexOf('function showConfirm(')), ctx);
vm.runInContext(src.slice(src.indexOf('async function refreshVoiceMetadata()'), src.indexOf('let _voiceResourcesRefreshedAt =')), ctx);
vm.runInContext(src.slice(src.indexOf('let _voiceResourcesRefreshedAt ='), src.indexOf('function getVoicePanelSnapshot(')), ctx);
vm.runInContext(src.slice(src.indexOf('function getVoiceCardMetadata('), src.indexOf('function createVoiceCard(')), ctx);
vm.runInContext(src.slice(src.indexOf('async function loadVoices('), src.indexOf('window.selectVoiceVersion =')), ctx);
vm.runInContext(src.slice(src.indexOf('const voiceSaveQueue = createSerializedSaveQueue('), src.indexOf('function saveVoicesDebounced(')), ctx);
(async () => {
  await ctx.loadVoices();
  // Auto-save fires and advances revision from r1 -> r2 with updated seed_changes
  await queuedWrite({book_token: tok, voices: {NARRATOR: {type: 'custom', voice: 'Aiden', seed: '-1'}}});
  assert.strictEqual(vm.runInContext('_voiceCardsRevision', ctx), r1, '_voiceCardsRevision must stay at rendered card revision');
  assert.strictEqual(vm.runInContext('_voiceSeedRepairBannerRevision', ctx), r2, '_voiceSeedRepairBannerRevision must advance with auto-save');
  assert(bannerHtml.includes('NARRATOR'), 'Seed repair banner must update to include new unseeded entry');
  ctx.loadVoices = async () => {};
  await ctx.applyStableVoiceSeeds();
  const seedPost = posts.find(p => p.url === '/api/voice_config/seed_unseeded');
  assert(seedPost, 'applyStableVoiceSeeds must POST /api/voice_config/seed_unseeded after auto-save');
  assert.strictEqual(seedPost.data.revision, r2);
  assert.strictEqual(toasts.at(-1).kind, 'success');
  // Mid-click flush that changes seed_changes must refuse THAT click while updating the banner,
  // and the next click must succeed without a manual reload.
  const r3 = 'd'.repeat(64);
  const thirdSeeds = [{name: 'OLD_CHAR', seed: 12345}, {name: 'NARRATOR', seed: 67890}, {name: 'BOB', seed: 11111}];
  ctx.API.post = async (url, data) => {
    posts.push({url, data});
    if (url === '/api/voice_config/save') {
      return {status: 'saved', revision: r3, book_token: tok, seed_changes: thirdSeeds};
    }
    return {status: 'saved', changes: thirdSeeds, backup: 'voice_config.json.bak-2'};
  };
  let flushRan = false;
  ctx.flushVoiceSaves = async () => {
    if (!flushRan) {
      flushRan = true;
      await queuedWrite({book_token: tok, voices: {BOB: {type: 'custom', voice: 'Aiden', seed: '-1'}}});
    }
  };
  const beforeCount = posts.filter(p => p.url === '/api/voice_config/seed_unseeded').length;
  await ctx.applyStableVoiceSeeds();
  assert.strictEqual(posts.filter(p => p.url === '/api/voice_config/seed_unseeded').length, beforeCount,
    'Mid-click seed_changes change must refuse that click');
  assert(bannerHtml.includes('BOB'), 'Banner must still update to show new seed suggestions');
  assert(!/applyStableVoiceSeeds\(\)"\s+disabled/.test(bannerHtml),
    'Refused click during auto-save flush must not leave Apply button disabled');
  assert(/applyStableVoiceSeeds\(\)"\s*>/.test(bannerHtml),
    'Apply button must be enabled in refreshed banner without a Voices reload');
  await ctx.applyStableVoiceSeeds();
  const secondSeedPost = posts.filter(p => p.url === '/api/voice_config/seed_unseeded').at(-1);
  assert.strictEqual(secondSeedPost.data.revision, r3, 'Second click after reviewing updated banner must succeed');
})().catch(e => { console.error(e); process.exitCode = 1; });
"""
        res = subprocess.run(["node", "-e", harness, str(js_path)], capture_output=True, text=True, timeout=10)
        self.assertEqual(res.returncode, 0, res.stdout + res.stderr)

    def test_narrator_strategy_returns_updated_seed_changes(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            script_path = root / "annotated_script.json"
            voice_path = root / "voice_config.json"
            script_path.write_text(
                json.dumps([{"speaker": "NARRATOR", "text": "Once upon a time."}]),
                encoding="utf-8",
            )
            voice_path.write_text(
                json.dumps({"OTHER_TAB_NEW": {"type": "custom", "voice": "Ryan", "seed": -1}}),
                encoding="utf-8",
            )
            with patch_family(VOICE_ROUTE_MODULES, "VOICE_CONFIG_PATH", str(voice_path)), \
                 patch_family(VOICE_ROUTE_MODULES, "SCRIPT_PATH", str(script_path)), \
                 patch.object(core, "DATA_DIR", str(root)), \
                 patch.object(core, "VOICE_CONFIG_PATH", str(voice_path)), \
                 patch.object(core, "SCRIPT_PATH", str(script_path)):
                client = TestClient(app_module.app)
                snap = client.get("/api/voice_config/snapshot").json()
                # NARRATOR is absent from voice_config.json, so saving narrator strategy
                # creates an unseeded NARRATOR entry while OTHER_TAB_NEW is also unseeded.
                resp = client.post(
                    "/api/narrator/strategy",
                    json={"strategy": "chapter", "book_token": snap["book_token"]},
                )
                self.assertEqual(resp.status_code, 200, resp.text)
                body = resp.json()
                self.assertIn("seed_changes", body)
                self.assertEqual({c["name"] for c in body["seed_changes"]}, {"OTHER_TAB_NEW", "NARRATOR"})
                self.assertEqual(body["status"], "saved")

    def test_narrator_strategy_seed_banner_safeguard_and_reload_reset_js(self):
        js_path = (build_frontend_js_dir() / 'app-core.js')
        harness = r"""
const fs = require('fs'), vm = require('vm'), assert = require('assert');
const src = fs.readFileSync(process.argv[1], 'utf8');
const r1 = 'a'.repeat(64), r2 = 'b'.repeat(64), r3 = 'd'.repeat(64), r4 = 'e'.repeat(64), tok = 'c'.repeat(64);
const initialSeeds = [{name: 'OLD_CHAR', seed: 12345}];
const narratorSeeds = [{name: 'OLD_CHAR', seed: 12345}, {name: 'OTHER_TAB_NEW', seed: 54321}];
let snapshotToReturn = {
  book_token: tok, book_identity_token: 'id1', revision: r1, book_id: 'book2',
  voices: [{name: 'NARRATOR', line_count: 1, config: {type: 'custom', voice: 'Aiden', seed: '5'}}],
  seed_changes: initialSeeds
};
const posts = [], toasts = [];
let bannerHtml = '';
const existingBanner = {
  get outerHTML() { return bannerHtml; },
  set outerHTML(v) { bannerHtml = v; },
  remove() { bannerHtml = ''; }
};
const container = {
  _html: '',
  get innerHTML() { return this._html; },
  set innerHTML(v) { this._html = v; bannerHtml = v; },
  querySelector(sel) { return sel === '[data-voice-seed-repair="1"]' && bannerHtml ? existingBanner : null; },
  insertAdjacentHTML(_pos, html) { bannerHtml = html; }
};
let queuedWrite = null;
let narratorReply = () => ({status: 'saved', strategy: 'chapter', revision: r2});
const ctx = {
  window: null, console, performance: {now: () => 0},
  localStorage: {getItem: () => null, setItem: () => {}, removeItem: () => {}},
  document: {getElementById: id => id === 'voices-list' ? container : null},
  currentBookFilename: 'book2.json', _bookSelectionEpoch: 1,
  _voiceResourcesRefreshedAt: -Infinity, _voiceRecoveryDrafts: [],
  _voiceSaveSnapshot: null, _voiceCardsRevision: null, _voiceCardsBookToken: null,
  _voiceDraftRecord: null, _voiceDraftStorageError: false, _voiceStatusClearTimer: null,
  clearTimeout: () => {},
  createSerializedSaveQueue: opts => {
    queuedWrite = opts.write;
    return {isDirty: () => false, getRevision: () => 0};
  },
  removeVoiceDraftRecord: () => {}, saveVoiceDraftRecord: () => {},
  escapeHtml: s => String(s),
  t: (k, e, v = {}) => Object.keys(v).reduce((s, n) => s.split('{' + n + '}').join(String(v[n])), String(e)),
  formatUiSafetyText: (k, e, v = {}) => Object.keys(v).reduce((s, n) => s.split('{' + n + '}').join(String(v[n])), String(e)),
  tSafety: (k, e) => ({primary: e, secondary: null}),
  uiMessageMarkup: (k, e) => e,
  showToast: (m, kind) => toasts.push({m, kind}),
  renderVoiceDrafts: () => {}, ensureVoiceRosterCache: () => {},
  getVoiceListFocusSnapshot: () => null, getVoicePanelSnapshot: () => null,
  restoreVoicePanels: () => {}, restoreVoiceListFocus: () => {},
  getStateVoiceCardsMarkup: () => '',
  refreshVoicesScope: () => {}, updateNarratorPreviewFields: () => {},
  loadCastLibrary: async () => {}, renderReadyCount: () => {}, onToggleHideReady: () => {},
  createVoiceCard: () => '<article>card</article>',
  flushVoiceSaves: async () => {}, saveVoicesDebounced: () => {},
  API: {
    get: async url => url === '/api/voice_config/snapshot' ? snapshotToReturn : [],
    post: async (url, data) => {
      posts.push({url, data});
      if (url === '/api/narrator/strategy') { return await narratorReply(data); }
      if (url === '/api/voice_config/save') {
        return {status: 'saved', revision: r2, book_token: tok, seed_changes: initialSeeds};
      }
      if (url === '/api/voice_config/seed_unseeded') {
        return {status: 'saved', changes: narratorSeeds, backup: 'b'};
      }
      throw new Error('Unexpected POST ' + url);
    }
  }
};
ctx.window = ctx;
vm.createContext(ctx);
const cut = (a, b) => src.slice(src.indexOf(a), src.indexOf(b));
vm.runInContext(cut('function showActionError(', 'function showConfirm('), ctx);
vm.runInContext(cut('async function refreshVoiceMetadata()', 'let _voiceResourcesRefreshedAt ='), ctx);
vm.runInContext(cut('let _voiceResourcesRefreshedAt =', 'function getVoicePanelSnapshot('), ctx);
vm.runInContext(cut('function getVoiceCardMetadata(', 'function createVoiceCard('), ctx);
vm.runInContext(cut('async function loadVoices(', 'window.selectVoiceVersion ='), ctx);
vm.runInContext(cut('window.saveNarratorStrategy =', 'window.updateNarratorPreviewFields ='), ctx);
vm.runInContext(cut('const voiceSaveQueue = createSerializedSaveQueue(', 'function saveVoicesDebounced('), ctx);
(async () => {
  // 1. Narrator save returning NO seed_changes must NOT bless r2 -> Apply refuses as main does.
  await ctx.loadVoices();
  await ctx.saveNarratorStrategy('chapter');
  const origLoadVoices = ctx.loadVoices;
  ctx.loadVoices = async () => {};
  await ctx.applyStableVoiceSeeds();
  assert.strictEqual(posts.filter(p => p.url === '/api/voice_config/seed_unseeded').length, 0,
    'Narrator save without seed_changes must refuse Apply stable seeds');
  assert.strictEqual(toasts.at(-1).kind, 'error');

  // 2. Reload resets banner revision (kills M9): after an auto-save sets banner revision to r2,
  //    a full reload returning r3 must reset the stale banner revision so Apply posts r3.
  ctx.loadVoices = origLoadVoices;
  snapshotToReturn = { ...snapshotToReturn, revision: r1, seed_changes: initialSeeds };
  await ctx.loadVoices();
  await queuedWrite({book_token: tok, voices: {NARRATOR: {type: 'custom', voice: 'Aiden', seed: '5'}}});
  assert.strictEqual(vm.runInContext('_voiceSeedRepairBannerRevision', ctx), r2);
  snapshotToReturn = { ...snapshotToReturn, revision: r3, seed_changes: initialSeeds };
  await ctx.loadVoices();
  assert.strictEqual(vm.runInContext('_voiceSeedRepairBannerRevision', ctx), null,
    'loadVoices must reset _voiceSeedRepairBannerRevision');
  ctx.loadVoices = async () => {};
  await ctx.applyStableVoiceSeeds();
  assert.strictEqual(posts.filter(p => p.url === '/api/voice_config/seed_unseeded').at(-1).data.revision, r3,
    'Apply after reload must use reloaded revision r3, not stale banner revision r2');

  // 3. In-flight narrator save that adds a new unseeded entry (another tab or created {})
  //    must refuse the in-flight click while updating the banner to list the new entry,
  //    and only allow Apply on the next click after the banner lists it.
  let releaseNarrator, notifyNarratorStarted;
  const narratorStarted = new Promise(resolve => { notifyNarratorStarted = resolve; });
  narratorReply = () => new Promise(resolve => {
    releaseNarrator = () => resolve({status: 'saved', strategy: 'focus', revision: r4, seed_changes: narratorSeeds});
    notifyNarratorStarted();
  });
  const savePromise = ctx.saveNarratorStrategy('focus');
  await narratorStarted;
  const beforeClicks = posts.filter(p => p.url === '/api/voice_config/seed_unseeded').length;
  const applyPromise = ctx.applyStableVoiceSeeds();
  releaseNarrator();
  await Promise.all([savePromise, applyPromise]);
  assert.strictEqual(posts.filter(p => p.url === '/api/voice_config/seed_unseeded').length, beforeClicks,
    'In-flight narrator save that changes seed_changes must refuse that click');
  assert(bannerHtml.includes('OTHER_TAB_NEW'), 'Banner must update to list the new unseeded entry');
  assert(!/applyStableVoiceSeeds\(\)"\s+disabled/.test(bannerHtml),
    'Refused click during narrator save must not leave Apply button disabled');
  assert(/applyStableVoiceSeeds\(\)"\s*>/.test(bannerHtml),
    'Apply button must be enabled in refreshed banner without a Voices reload');
  await ctx.applyStableVoiceSeeds();
  assert.strictEqual(posts.filter(p => p.url === '/api/voice_config/seed_unseeded').at(-1).data.revision, r4,
    'Next click after reviewing updated banner must succeed at r4');
})().catch(e => { console.error(e); process.exitCode = 1; });
"""
        res = subprocess.run(["node", "-e", harness, str(js_path)], capture_output=True, text=True, timeout=10)
        self.assertEqual(res.returncode, 0, res.stdout + res.stderr)

    def test_seed_repair_banner_book_token_guards_js(self):
        js_path = (build_frontend_js_dir() / 'app-core.js')
        harness = r"""
const fs = require('fs'), vm = require('vm'), assert = require('assert');
const src = fs.readFileSync(process.argv[1], 'utf8');
const r1 = 'a'.repeat(64), r2 = 'b'.repeat(64), r3 = 'd'.repeat(64);
const tokA = '1'.repeat(64), tokB = '2'.repeat(64);
const seedsA = [{name: 'BOOK_A_CHAR', seed: 111}];
const seedsB = [{name: 'BOOK_B_CHAR', seed: 222}];
const posts = [], toasts = [];
let bannerHtml = '';
const existingBanner = {
  get outerHTML() { return bannerHtml; },
  set outerHTML(v) { bannerHtml = v; },
  remove() { bannerHtml = ''; }
};
const container = {
  _html: '',
  get innerHTML() { return this._html; },
  set innerHTML(v) { this._html = v; bannerHtml = v; },
  querySelector(sel) { return sel === '[data-voice-seed-repair="1"]' && bannerHtml ? existingBanner : null; },
  insertAdjacentHTML(_pos, html) { bannerHtml = html; }
};
const ctx = {
  window: null, console, performance: {now: () => 0},
  document: {getElementById: id => id === 'voices-list' ? container : null},
  _voiceSaveSnapshot: null,
  voiceSaveQueue: {isDirty: () => false, getRevision: () => 0},
  escapeHtml: s => String(s),
  t: (k, e, v = {}) => Object.keys(v).reduce((s, n) => s.split('{' + n + '}').join(String(v[n])), String(e)),
  formatUiSafetyText: (k, e, v = {}) => Object.keys(v).reduce((s, n) => s.split('{' + n + '}').join(String(v[n])), String(e)),
  tSafety: (k, e) => ({primary: e, secondary: null}),
  uiMessageMarkup: (k, e) => e,
  showToast: (m, kind) => toasts.push({m, kind}),
  flushVoiceSaves: async () => {},
  loadVoices: async () => {},
  API: {
    post: async (url, data) => {
      posts.push({url, data});
      return {status: 'saved', changes: seedsB, backup: 'b'};
    }
  }
};
ctx.window = ctx;
vm.createContext(ctx);
const cut = (a, b) => src.slice(src.indexOf(a), src.indexOf(b));
vm.runInContext(cut('function showActionError(', 'function showConfirm('), ctx);
vm.runInContext(cut('let _voiceResourcesRefreshedAt =', 'function getVoicePanelSnapshot('), ctx);
(async () => {
  // 1. Stale ACK from book A must not advance banner when rendered cards belong to book B (O3).
  vm.runInContext(`
    _voiceCardsBookToken = '${tokB}';
    _voiceCardsRevision = '${r1}';
    _voiceSeedRepairBannerBookToken = null;
    _voiceSeedRepairBannerRevision = null;
    _voiceSaveSnapshot = {book_token: '${tokB}', revision: '${r1}', seed_changes: ${JSON.stringify(seedsB)}};
  `, ctx);
  ctx.syncVoiceSaveSeedRepair(r1, tokA, {revision: r2, seed_changes: seedsA});
  assert.strictEqual(vm.runInContext('_voiceSeedRepairBannerRevision', ctx), null,
    'ACK for another book token must not advance banner revision');
  assert.strictEqual(vm.runInContext('_voiceSeedRepairBannerBookToken', ctx), null);

  // 2. Banner revision from book A must not chain an ACK for book B whose cards are at r3 (O2).
  vm.runInContext(`
    _voiceCardsBookToken = '${tokB}';
    _voiceCardsRevision = '${r3}';
    _voiceSeedRepairBannerBookToken = '${tokA}';
    _voiceSeedRepairBannerRevision = '${r1}';
    _voiceSaveSnapshot = {book_token: '${tokB}', revision: '${r1}', seed_changes: ${JSON.stringify(seedsB)}};
  `, ctx);
  ctx.syncVoiceSaveSeedRepair(r1, tokB, {revision: r2, seed_changes: seedsB});
  assert.strictEqual(vm.runInContext('_voiceSeedRepairBannerRevision', ctx), r1,
    'Stale banner revision from book A must not allow chaining book B ACK');
  assert.strictEqual(vm.runInContext('_voiceSeedRepairBannerBookToken', ctx), tokA);

  // 3. applyStableVoiceSeeds must ignore a banner revision belonging to book A (O5).
  vm.runInContext(`
    _voiceCardsBookToken = '${tokB}';
    _voiceCardsRevision = '${r3}';
    _voiceSeedRepairBannerBookToken = '${tokA}';
    _voiceSeedRepairBannerRevision = '${r2}';
    _voiceSaveSnapshot = {book_token: '${tokB}', revision: '${r2}', seed_changes: ${JSON.stringify(seedsB)}};
  `, ctx);
  await ctx.applyStableVoiceSeeds();
  assert.strictEqual(posts.length, 0,
    'applyStableVoiceSeeds must not accept a banner revision from another book token');
  assert.strictEqual(toasts.at(-1).kind, 'error');

  // 4. A refused click must not re-render book A's banner from book B's snapshot (#3502).
  bannerHtml = '<div data-voice-seed-repair="1">BOOK_A_CHAR</div>';
  vm.runInContext(`
    _voiceCardsBookToken = '${tokA}';
    _voiceCardsRevision = '${r1}';
    _voiceSeedRepairBannerBookToken = null;
    _voiceSeedRepairBannerRevision = null;
    _voiceSaveSnapshot = {book_token: '${tokB}', revision: '${r1}', seed_changes: ${JSON.stringify(seedsB)}};
  `, ctx);
  await ctx.applyStableVoiceSeeds();
  assert.strictEqual(posts.length, 0);
  assert.ok(bannerHtml.includes('BOOK_A_CHAR') && !bannerHtml.includes('BOOK_B_CHAR'),
    'banner for book A must not show book B seeds: ' + bannerHtml);

  // 5. A refused click must not insert a banner where none was shown.
  bannerHtml = '';
  vm.runInContext(`
    _voiceCardsBookToken = '${tokB}';
    _voiceCardsRevision = '${r3}';
    _voiceSaveSnapshot = {book_token: '${tokB}', revision: '${r1}', seed_changes: ${JSON.stringify(seedsB)}};
  `, ctx);
  await ctx.applyStableVoiceSeeds();
  assert.strictEqual(posts.length, 0);
  assert.strictEqual(bannerHtml, '', 'refused click must not insert a banner');
})().catch(e => { console.error(e); process.exitCode = 1; });
"""
        res = subprocess.run(["node", "-e", harness, str(js_path)], capture_output=True, text=True, timeout=10)
        self.assertEqual(res.returncode, 0, res.stdout + res.stderr)

    def test_apply_refusal_after_mid_click_voices_reload_reenables_button_js(self):
        js_path = (build_frontend_js_dir() / 'app-core.js')
        harness = r"""
const fs = require('fs'), vm = require('vm'), assert = require('assert');
const src = fs.readFileSync(process.argv[1], 'utf8');
const r1 = 'a'.repeat(64), r2 = 'b'.repeat(64), r3 = 'd'.repeat(64), tok = 'c'.repeat(64);
const initialSeeds = [{name: 'OLD_CHAR', seed: 12345}];
const reloadedSeeds = [{name: 'OLD_CHAR', seed: 12345}, {name: 'RELOADED_CHAR', seed: 67890}];
let snapshotToReturn = {
  book_token: tok, book_identity_token: 'id1', revision: r1, book_id: 'book2',
  voices: [{name: 'NARRATOR', line_count: 1, config: {type: 'custom', voice: 'Aiden', seed: '5'}}],
  seed_changes: initialSeeds
};
const posts = [], toasts = [];
let bannerHtml = '';
const existingBanner = {
  get outerHTML() { return bannerHtml; },
  set outerHTML(v) { bannerHtml = v; },
  remove() { bannerHtml = ''; }
};
const container = {
  _html: '',
  get innerHTML() { return this._html; },
  set innerHTML(v) { this._html = v; bannerHtml = v; },
  querySelector(sel) { return sel === '[data-voice-seed-repair="1"]' && bannerHtml ? existingBanner : null; },
  insertAdjacentHTML(_pos, html) { bannerHtml = html; }
};
let queuedWrite = null;
const ctx = {
  window: null, console, performance: {now: () => 0},
  localStorage: {getItem: () => null, setItem: () => {}, removeItem: () => {}},
  document: {getElementById: id => id === 'voices-list' ? container : null},
  currentBookFilename: 'book2.json', _bookSelectionEpoch: 1,
  _voiceResourcesRefreshedAt: -Infinity, _voiceRecoveryDrafts: [],
  _voiceSaveSnapshot: null, _voiceCardsRevision: null, _voiceCardsBookToken: null,
  _voiceDraftRecord: null, _voiceDraftStorageError: false, _voiceStatusClearTimer: null,
  clearTimeout: () => {},
  createSerializedSaveQueue: opts => {
    queuedWrite = opts.write;
    return {isDirty: () => false, getRevision: () => 0};
  },
  removeVoiceDraftRecord: () => {}, saveVoiceDraftRecord: () => {},
  escapeHtml: s => String(s),
  t: (k, e, v = {}) => Object.keys(v).reduce((s, n) => s.split('{' + n + '}').join(String(v[n])), String(e)),
  formatUiSafetyText: (k, e, v = {}) => Object.keys(v).reduce((s, n) => s.split('{' + n + '}').join(String(v[n])), String(e)),
  tSafety: (k, e) => ({primary: e, secondary: null}),
  uiMessageMarkup: (k, e) => e,
  showToast: (m, kind) => toasts.push({m, kind}),
  renderVoiceDrafts: () => {}, ensureVoiceRosterCache: () => {},
  getVoiceListFocusSnapshot: () => null, getVoicePanelSnapshot: () => null,
  restoreVoicePanels: () => {}, restoreVoiceListFocus: () => {},
  getStateVoiceCardsMarkup: () => '',
  refreshVoicesScope: () => {}, updateNarratorPreviewFields: () => {},
  loadCastLibrary: async () => {}, renderReadyCount: () => {}, onToggleHideReady: () => {},
  createVoiceCard: () => '<article>card</article>',
  flushVoiceSaves: async () => {}, saveVoicesDebounced: () => {},
  API: {
    get: async url => url === '/api/voice_config/snapshot' ? snapshotToReturn : [],
    post: async (url, data) => {
      posts.push({url, data});
      if (url === '/api/voice_config/save') {
        return {status: 'saved', revision: r2, book_token: tok, seed_changes: initialSeeds};
      }
      if (url === '/api/voice_config/seed_unseeded') {
        return {status: 'saved', changes: reloadedSeeds, backup: 'voice_config.json.bak-1'};
      }
      throw new Error('Unexpected POST ' + url);
    }
  }
};
ctx.window = ctx;
vm.createContext(ctx);
const cut = (a, b) => src.slice(src.indexOf(a), src.indexOf(b));
vm.runInContext(cut('function showActionError(', 'function showConfirm('), ctx);
vm.runInContext(cut('async function refreshVoiceMetadata()', 'let _voiceResourcesRefreshedAt ='), ctx);
vm.runInContext(cut('let _voiceResourcesRefreshedAt =', 'function getVoicePanelSnapshot('), ctx);
vm.runInContext(cut('function getVoiceCardMetadata(', 'function createVoiceCard('), ctx);
vm.runInContext(cut('async function loadVoices(', 'window.selectVoiceVersion ='), ctx);
vm.runInContext(cut('const voiceSaveQueue = createSerializedSaveQueue(', 'function saveVoicesDebounced('), ctx);
(async () => {
  await ctx.loadVoices();
  await queuedWrite({book_token: tok, voices: {NARRATOR: {type: 'custom', voice: 'Aiden', seed: '5'}}});
  assert.strictEqual(vm.runInContext('_voiceSeedRepairBannerBookToken', ctx), tok);
  assert.strictEqual(vm.runInContext('_voiceSeedRepairBannerRevision', ctx), r2);
  const origLoadVoices = ctx.loadVoices;
  snapshotToReturn = { ...snapshotToReturn, revision: r3, seed_changes: reloadedSeeds };
  let reloadRan = false;
  ctx.flushVoiceSaves = async () => {
    if (!reloadRan) {
      reloadRan = true;
      await origLoadVoices();
      assert(/applyStableVoiceSeeds\(\)"\s+disabled/.test(bannerHtml),
        'Reload while Apply waits renders the banner button disabled');
      assert.strictEqual(vm.runInContext('_voiceCardsBookToken', ctx), tok);
      assert.strictEqual(vm.runInContext('_voiceSeedRepairBannerBookToken', ctx), null,
        'Reload resets _voiceSeedRepairBannerBookToken to null');
    }
  };
  await ctx.applyStableVoiceSeeds();
  assert.strictEqual(reloadRan, true, 'Mid-click reload must have run');
  assert.strictEqual(posts.filter(p => p.url === '/api/voice_config/seed_unseeded').length, 0,
    'Mid-click reload that changes seed_changes must refuse that click');
  assert.strictEqual(toasts.at(-1).kind, 'error');
  assert(bannerHtml.includes('RELOADED_CHAR'), 'Refreshed banner must list reloaded seed suggestions');
  assert(!/applyStableVoiceSeeds\(\)"\s+disabled/.test(bannerHtml),
    'Refused click after mid-click Voices reload must not leave Apply button disabled');
  assert(/applyStableVoiceSeeds\(\)"\s*>/.test(bannerHtml),
    'Apply button must be enabled in refreshed banner without another reload');
  await ctx.applyStableVoiceSeeds();
  const seedPost = posts.filter(p => p.url === '/api/voice_config/seed_unseeded').at(-1);
  assert(seedPost, 'Next click after reviewing reloaded banner must POST /api/voice_config/seed_unseeded');
  assert.strictEqual(seedPost.data.revision, r3);
  assert.strictEqual(toasts.at(-1).kind, 'success');
})().catch(e => { console.error(e); process.exitCode = 1; });
"""
        res = subprocess.run(["node", "-e", harness, str(js_path)], capture_output=True, text=True, timeout=10)
        self.assertEqual(res.returncode, 0, res.stdout + res.stderr)


class Bug3VoiceLibraryCreateCastExistOkTests(unittest.TestCase):
    """Bug 3: keepCurrentVoicesIfAsked must not trigger a routine 409 when the cast exists."""

    def test_library_publish_never_falls_back_to_a_non_atomic_write(self):
        with patch.object(vl_router, "_lock_voice_library", return_value=contextlib.nullcontext()), \
             patch.object(vl_router, "_load_voice_library", return_value={}), \
             patch.object(vl_router, "atomic_json_write") as write:
            self.assertEqual(vl_router._mutate_voice_library(lambda lib: "done"), "done")
        write.assert_called_once()
        self.assertIs(write.call_args.kwargs.get("allow_nonatomic_fallback"), False)

    def test_create_cast_exist_ok_returns_200_without_409(self):
        with tempfile.TemporaryDirectory() as tmp:
            lib_path = Path(tmp) / "voice_library.json"
            lib_path.write_text(
                json.dumps({"casts": {"synthetic_series": {"members": {"ALICE": {"name": "ALICE"}}}}, "shared": {}}),
                encoding="utf-8",
            )
            with patch.object(vl_router, "VOICE_LIBRARY_PATH", str(lib_path)), \
                 patch.object(core, "VOICE_LIBRARY_PATH", str(lib_path)):
                client = TestClient(app_module.app)
                # Default exist_ok=False still refuses with 409.
                r_default = client.post("/api/voice_library/casts", json={"name": "synthetic_series"})
                self.assertEqual(r_default.status_code, 409)
                # exist_ok=True returns 200, preserves existing members, and skips rewriting the file.
                with patch.object(vl_router, "atomic_json_write", wraps=vl_router.atomic_json_write) as write_mock:
                    r_ok = client.post("/api/voice_library/casts", json={"name": "synthetic_series", "exist_ok": True})
                    self.assertEqual(r_ok.status_code, 200, r_ok.text)
                    self.assertEqual(r_ok.json(), {"status": "exists", "name": "synthetic_series"})
                    write_mock.assert_not_called()
                saved = json.loads(lib_path.read_text(encoding="utf-8"))
                self.assertIn("ALICE", saved["casts"]["synthetic_series"]["members"])
                # exist_ok=True on a brand-new cast creates it and returns status='created'.
                with patch.object(vl_router, "atomic_json_write", wraps=vl_router.atomic_json_write) as write_mock:
                    r_new = client.post("/api/voice_library/casts", json={"name": "brand_new_cast", "exist_ok": True})
                    self.assertEqual(r_new.status_code, 200, r_new.text)
                    self.assertEqual(r_new.json(), {"status": "created", "name": "brand_new_cast"})
                    write_mock.assert_called_once()

    def test_keep_current_voices_sends_exist_ok_js(self):
        js_path = (build_frontend_js_dir() / 'app-core.js')
        harness = r"""
const fs = require('fs'), vm = require('vm'), assert = require('assert');
const src = fs.readFileSync(process.argv[1], 'utf8');
const posts = [];
const ctx = {
  document: {
    getElementById: id => id === 'voices-keep-wrap' ? {style: {display: ''}} : id === 'voices-keep-in-library' ? {checked: true} : null
  },
  _voicesScopeState: () => ({have: ['ALICE']}),
  _keepCastName: () => 'synthetic_series',
  t: (_k, e) => e,
  showToast: () => {},
  showActionError: (_m, e) => { throw e; },
  loadCastLibrary: async () => {},
  API: { post: async (url, data) => { posts.push({url, data}); return {status: 'ok'}; } }
};
vm.createContext(ctx);
vm.runInContext(src.slice(src.indexOf('async function keepCurrentVoicesIfAsked()'), src.indexOf('async function generatePersonas()')), ctx);
(async () => {
  const ok = await ctx.keepCurrentVoicesIfAsked();
  assert.strictEqual(ok, true);
  assert.strictEqual(posts[0].url, '/api/voice_library/casts');
  assert.strictEqual(posts[0].data.exist_ok, true);
  assert.strictEqual(posts[1].url, '/api/voice_library/save');
})().catch(e => { console.error(e); process.exitCode = 1; });
"""
        res = subprocess.run(["node", "-e", harness, str(js_path)], capture_output=True, text=True, timeout=10)
        self.assertEqual(res.returncode, 0, res.stdout + res.stderr)


class Bugs456ExternalPersonaDesignTests(unittest.TestCase):
    """Bugs 4, 5, 6: External TTS mode must dispatch persona previews and
    design_from_chosen_line through external_tts_design, and must not switch
    failed entries to unsupported type='design'."""

    def test_external_persona_preview_uses_external_design_and_saves_clone(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            expected_previews_dir = os.path.join(str(root), "designed_voices", "previews")
            created_wavs = []

            def fake_ext_design(_engine, **kwargs):
                wav_path = Path(kwargs["previews_dir"]) / ("preview_" + "a" * 32 + ".wav")
                _write_silence_wav(wav_path)
                created_wavs.append(wav_path)
                return str(wav_path), kwargs.get("language_hint")

            engine = TTSEngine({"tts": {"mode": "external", "external_url": "http://127.0.0.1:7860", "language": "Japanese"}})
            voice_config = {"ALICE": {"type": "custom", "voice": "Aiden"}}
            with patch("external_tts_design.generate_external_design",
                       side_effect=fake_ext_design) as ext_design:
                ok = personas._save_generated_preview(
                    str(root), engine, voice_config, "ALICE",
                    "Warm, steady narrator voice.", "Good morning, everyone.",
                    book_id="synthetic_book",
                )
            self.assertTrue(ok)
            ext_design.assert_called_once()
            call_args, call_kwargs = ext_design.call_args
            self.assertIs(call_args[0], engine)
            self.assertEqual(call_kwargs["description"], "Warm, steady narrator voice.")
            self.assertEqual(call_kwargs["sample_text"], "Good morning, everyone.")
            self.assertIsNone(call_kwargs["language"])
            self.assertEqual(call_kwargs["language_hint"], "Japanese")
            self.assertEqual(call_kwargs["seed"], -1)
            self.assertEqual(call_kwargs["previews_dir"], expected_previews_dir)
            self.assertEqual(voice_config["ALICE"]["type"], "clone")
            self.assertTrue(voice_config["ALICE"]["ref_audio"].startswith("designed_voices/persona/"))
            self.assertTrue((root / voice_config["ALICE"]["ref_audio"]).is_file())
            self.assertEqual(len(created_wavs), 1)
            self.assertFalse(created_wavs[0].exists(), "Temporary Designer preview must be cleaned up")
            self.assertEqual(list(Path(expected_previews_dir).glob("preview_*.wav")), [])

    def test_external_design_from_chosen_line_uses_external_design(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            previews_dir = root / "designed_voices" / "previews"
            temp_wav = previews_dir / ("preview_" + "b" * 32 + ".wav")
            _write_silence_wav(temp_wav)
            engine = TTSEngine({"tts": {"mode": "external", "external_url": "http://127.0.0.1:7860"}})
            voice_config = {
                "ALICE": {
                    "type": "clone",
                    "description": "Warm, steady narrator voice.",
                    "ref_audio": "designed_voices/persona/old.wav",
                    "ref_text": "Old line.",
                }
            }
            with patch("external_tts_design.generate_external_design",
                       return_value=(str(temp_wav), None)) as ext_design:
                updated = personas.design_from_chosen_line(
                    voice_config, "ALICE", "Good morning, everyone.",
                    ["Good morning, everyone."], engine, str(root),
                    book_id="synthetic_book",
                )
            ext_design.assert_called_once()
            self.assertEqual(updated["ALICE"]["type"], "clone")
            self.assertEqual(updated["ALICE"]["ref_text"], "Good morning, everyone.")
            self.assertTrue((root / updated["ALICE"]["ref_audio"]).is_file())

    def test_external_preview_failure_preserves_existing_voice_type(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            engine = TTSEngine({"tts": {"mode": "external", "external_url": "http://127.0.0.1:7860"}})
            voice_config = {"ALICE": {"type": "custom", "voice": "Aiden"}}
            # External server reports no design endpoint -> returns None -> UnsupportedVoiceBackendError.
            with patch("external_tts_design.generate_external_design", return_value=None):
                ok = personas._save_generated_preview(
                    str(root), engine, voice_config, "ALICE",
                    "Warm, steady narrator voice.", "Good morning, everyone.",
                    book_id="synthetic_book",
                )
            self.assertFalse(ok)
            self.assertEqual(voice_config["ALICE"].get("type"), "custom")
            self.assertEqual(voice_config["ALICE"]["description"], "Warm, steady narrator voice.")
            self.assertEqual(voice_config["ALICE"]["ref_text"], "Good morning, everyone.")
            self.assertEqual(voice_config["ALICE"]["persona_status"], "generated")

    def test_external_server_without_design_falls_back_to_unsupported_backend_error(self):
        with tempfile.TemporaryDirectory() as tmp:
            engine = TTSEngine({"tts": {"mode": "external", "external_url": "http://127.0.0.1:7860"}})
            with patch("external_tts_design.generate_external_design", return_value=None):
                with self.assertRaises(UnsupportedVoiceBackendError):
                    elinalise_advanced_personas._generate_persona_preview_wav(
                        tmp, engine, "Warm, steady narrator voice.", "Good morning, everyone."
                    )

    def test_local_preview_failure_preserves_key_order(self):
        with tempfile.TemporaryDirectory() as tmp:
            engine = Mock()
            engine.mode = "local"
            engine.generate_voice_design.side_effect = RuntimeError("local design unavailable")
            voice_config = {}
            ok = personas._save_generated_preview(
                tmp, engine, voice_config, "ALICE",
                "Warm, steady narrator voice.", "Good morning, everyone.",
                book_id="synthetic_book",
            )
            self.assertFalse(ok)
            self.assertEqual(
                list(voice_config["ALICE"].keys()),
                ["type", "description", "ref_text", "persona_status"],
            )
            self.assertEqual(voice_config["ALICE"]["type"], "design")
            self.assertEqual(voice_config["ALICE"]["persona_status"], "generated")

    def test_is_external_design_engine_shared_helper(self):
        from external_tts_design import is_external_design_engine
        ext_engine = TTSEngine({"tts": {"mode": "external", "external_url": "http://127.0.0.1:7860"}})
        local_engine = Mock(mode="local")
        self.assertTrue(is_external_design_engine(ext_engine))
        self.assertFalse(is_external_design_engine(local_engine))
        self.assertFalse(is_external_design_engine(None))


if __name__ == "__main__":
    unittest.main()
