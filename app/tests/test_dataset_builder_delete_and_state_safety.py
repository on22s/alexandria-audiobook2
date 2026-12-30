"""Regression tests for Dataset Builder delete safety (#4035, #4078) and corrupt state.json handling (#4078)."""

import asyncio
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import wave

from fastapi import FastAPI, HTTPException
from fastapi.responses import JSONResponse
from fastapi.testclient import TestClient

import core
from core import AppError
from routers import dataset_builder
from tests.refactor_patch_helpers import patch_family
from tests.test_support import can_symlink


def _make_test_app():
    app = FastAPI()

    @app.exception_handler(AppError)
    async def _handle_app_error(_request, exc: AppError):
        return JSONResponse(
            status_code=exc.status_code,
            content={"detail": exc.detail, "message_key": exc.message_key},
        )

    app.include_router(dataset_builder.router)
    return app


def _write_synthetic_wav(path: Path) -> bytes:
    with wave.open(str(path), "wb") as handle:
        handle.setnchannels(1)
        handle.setsampwidth(2)
        handle.setframerate(24000)
        handle.writeframes(bytes((1, 0)) * 240)
    return path.read_bytes()


def _deep_json_object(depth: int) -> str:
    return '{"a":' * depth + "1" + "}" * depth


def _deep_samples_json(depth: int) -> str:
    return '{"description":"warm","global_seed":"","samples":[' + _deep_json_object(depth) + "]}"


class DatasetBuilderDeleteAndStateSafetyTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.builder_dir = self.root / "dataset_builder"
        self.builder_dir.mkdir()
        self.datasets_dir = self.root / "lora_datasets"
        self.datasets_dir.mkdir()
        self.app = _make_test_app()
        for attr, value in (
            ("DATASET_BUILDER_DIR", str(self.builder_dir)),
            ("LORA_DATASETS_DIR", str(self.datasets_dir)),
            ("process_state", {"dataset_builder": {"running": False, "logs": [], "cancel": False}}),
        ):
            patcher = patch.object(dataset_builder, attr, value)
            patcher.start()
            self.addCleanup(patcher.stop)
        self.healthy_state = {
            "description": "warm narrator",
            "global_seed": "7",
            "samples": [
                {
                    "text": "A synthetic test sentence.",
                    "emotion": "calm",
                    "seed": "",
                    "status": "done",
                    "audio_url": "/dataset_builder/healthy/sample_000.wav",
                }
            ],
        }
        dataset_builder._save_builder_state("healthy", self.healthy_state)

    def _assert_no_local_path_leaked(self, response):
        self.assertNotIn(str(self.root), response.text)
        self.assertNotIn(str(self.builder_dir), response.text)

    # ── #4035: Dot-prefixed hidden directories and sibling route refusal ──

    def test_delete_rejects_dot_prefixed_hidden_dirs_and_files(self):
        hidden_dir = self.builder_dir / ".hidden_meta"
        hidden_dir.mkdir()
        hidden_marker = hidden_dir / "keep.txt"
        hidden_marker.write_bytes(b"must survive")

        hidden_file = self.builder_dir / ".hidden_file"
        hidden_file.write_bytes(b"hidden file must survive")

        lead_space_hidden = self.builder_dir / " .hidden"
        lead_space_hidden.mkdir()
        (lead_space_hidden / "state.json").write_text(
            json.dumps({"description": "hidden", "global_seed": "", "samples": []}),
            encoding="utf-8",
        )
        drive_dir = self.builder_dir / "C:foo"
        drive_dir.mkdir()

        with TestClient(self.app) as client:
            for target in (".hidden_meta", ".hidden_file", ".missing_hidden", "..hidden", " .hidden", "%20.hidden", "C:foo"):
                with self.subTest(target=target):
                    response = client.delete(f"/api/dataset_builder/{target}")
                    self.assertEqual(400, response.status_code, response.text)
                    self._assert_no_local_path_leaked(response)

            for direct in (".hidden_meta", " .hidden", "\t.hidden", "C:foo", "alias/../.hidden_meta", "healthy/.hidden", "healthy/sub", "healthy\\sub", "a\x00b"):
                with self.subTest(direct=direct):
                    with self.assertRaises(HTTPException) as raised:
                        asyncio.run(dataset_builder.dataset_builder_delete(direct))
                    self.assertEqual(400, raised.exception.status_code)

        self.assertTrue(hidden_dir.is_dir())
        self.assertTrue(lead_space_hidden.is_dir())
        self.assertTrue(drive_dir.is_dir())
        self.assertEqual(b"must survive", hidden_marker.read_bytes())
        self.assertEqual(b"hidden file must survive", hidden_file.read_bytes())

    def test_list_skips_dot_prefixed_dirs_and_keeps_valid_interior_dot_projects(self):
        hidden_dir = self.builder_dir / ".hidden_meta"
        hidden_dir.mkdir()
        (hidden_dir / "state.json").write_text(
            json.dumps({"description": "secret", "global_seed": "", "samples": []}),
            encoding="utf-8",
        )
        lead_space_hidden = self.builder_dir / " .hidden"
        lead_space_hidden.mkdir()
        (lead_space_hidden / "state.json").write_text(
            json.dumps({"description": "secret", "global_seed": "", "samples": []}),
            encoding="utf-8",
        )
        dataset_builder._save_builder_state("voice.v2", {"description": "v2", "global_seed": "", "samples": []})

        with TestClient(self.app) as client:
            response = client.get("/api/dataset_builder/list")
        self.assertEqual(200, response.status_code, response.text)
        names = [item["name"] for item in response.json()]
        self.assertEqual(["healthy", "voice.v2"], names)
        self.assertNotIn(".hidden_meta", names)
        self.assertNotIn(" .hidden", names)

    def test_sibling_routes_reject_dot_prefixed_names_without_targeting_non_dot_project(self):
        # Create both `.hidden` and `hidden` so a sanitizer stripping leading dots
        # would otherwise silently operate on `hidden`.
        hidden_dir = self.builder_dir / ".hidden"
        hidden_dir.mkdir()
        (hidden_dir / "state.json").write_text(
            json.dumps({"description": "hidden", "global_seed": "", "samples": []}),
            encoding="utf-8",
        )
        dataset_builder._save_builder_state("hidden", self.healthy_state)
        _write_synthetic_wav(self.builder_dir / "hidden" / "sample_000.wav")
        hidden_state_before = (self.builder_dir / "hidden" / "state.json").read_bytes()

        with TestClient(self.app) as client, \
             patch.object(dataset_builder, "check_global_gpu_lock"), \
             patch_family((core, dataset_builder), "claim_gpu_task") as claim, \
             patch.object(dataset_builder, "reserve_background_task") as reserve:
            for dot_name in (".hidden", " .hidden", "..hidden"):
                with self.subTest(dot_name=dot_name):
                    calls = [
                        ("status", client.get(f"/api/dataset_builder/status/{dot_name}")),
                        ("save", client.post("/api/dataset_builder/save", json={"name": dot_name})),
                        ("create", client.post("/api/dataset_builder/create", json={"name": dot_name})),
                        ("update_meta", client.post("/api/dataset_builder/update_meta", json={
                            "name": dot_name, "description": "changed", "global_seed": "9",
                        })),
                        ("update_rows", client.post("/api/dataset_builder/update_rows", json={
                            "name": dot_name, "rows": [{"text": "hello", "emotion": "", "seed": ""}],
                        })),
                        ("edit_rows", client.post("/api/dataset_builder/edit_rows", json={
                            "name": dot_name,
                            "expected_count": 1,
                            "edits": [{"index": 0, "expected_revision": "0" * 64, "row": {"text": "hello"}}],
                        })),
                        ("generate_sample", client.post("/api/dataset_builder/generate_sample", json={
                            "dataset_name": dot_name, "sample_index": 0, "description": "warm", "text": "hello",
                        })),
                        ("generate_batch", client.post("/api/dataset_builder/generate_batch", json={
                            "name": dot_name, "description": "warm", "samples": [{"text": "hello"}],
                        })),
                        ("cancel", client.post("/api/dataset_builder/cancel", params={"name": dot_name})),
                    ]
                    for label, resp in calls:
                        with self.subTest(route=label):
                            self.assertEqual(400, resp.status_code, f"{label} ({dot_name}): {resp.text}")
                            self._assert_no_local_path_leaked(resp)
            claim.assert_not_called()
            reserve.assert_not_called()

        self.assertEqual(hidden_state_before, (self.builder_dir / "hidden" / "state.json").read_bytes())
        self.assertFalse((self.datasets_dir / "hidden").exists())

    def test_valid_interior_dot_project_lifecycle_still_succeeds(self):
        with TestClient(self.app) as client:
            created = client.post("/api/dataset_builder/create", json={"name": "voice.lock"})
            self.assertEqual(200, created.status_code, created.text)
            self.assertEqual({"name": "voice.lock"}, created.json())

            status = client.get("/api/dataset_builder/status/voice.lock")
            self.assertEqual(200, status.status_code, status.text)

            updated = client.post("/api/dataset_builder/update_meta", json={
                "name": "voice.lock", "description": "crisp", "global_seed": "12",
            })
            self.assertEqual(200, updated.status_code, updated.text)

            deleted = client.delete("/api/dataset_builder/voice.lock")
            self.assertEqual(200, deleted.status_code, deleted.text)
            self.assertFalse((self.builder_dir / "voice.lock").exists())

    # ── #4078: Regular-file and symlink refusal on DELETE ──

    def test_delete_refuses_regular_file_without_500_or_deletion(self):
        plain_file = self.builder_dir / "plainfile"
        plain_file.write_bytes(b"not a directory")

        with TestClient(self.app) as client:
            response = client.delete("/api/dataset_builder/plainfile")

        self.assertEqual(404, response.status_code, response.text)
        self._assert_no_local_path_leaked(response)
        self.assertEqual(b"not a directory", plain_file.read_bytes())

    def test_delete_refuses_all_symlinks_and_in_lock_symlink_swap(self):
        plain_file = self.builder_dir / "plainfile"
        plain_file.write_bytes(b"keep file")
        healthy_before = (self.builder_dir / "healthy" / "state.json").read_bytes()

        # Platform-independent check for in-lock TOCTOU symlink swap before shutil.rmtree.
        real_islink = os.path.islink
        target_real = str((self.builder_dir / "healthy").resolve())
        calls = {"count": 0}

        def swap_to_symlink(path):
            if os.path.normpath(str(path)) == os.path.normpath(target_real):
                calls["count"] += 1
                # First call is in _get_builder_delete_target (False); second is inside lock (True).
                return calls["count"] >= 2
            return real_islink(path)

        with patch.object(dataset_builder.os.path, "islink", side_effect=swap_to_symlink), \
             patch.object(dataset_builder.shutil, "rmtree") as rmtree, \
             TestClient(self.app) as client:
            swapped = client.delete("/api/dataset_builder/healthy")
            self.assertEqual(400, swapped.status_code, swapped.text)
            self._assert_no_local_path_leaked(swapped)
            rmtree.assert_not_called()

        self.assertEqual(healthy_before, (self.builder_dir / "healthy" / "state.json").read_bytes())

        if can_symlink():
            outside = self.root / "outside_target"
            outside.mkdir()
            outside_sentinel = outside / "sentinel.txt"
            outside_sentinel.write_bytes(b"outside")

            (self.builder_dir / "escape_link").symlink_to(outside, target_is_directory=True)
            (self.builder_dir / "root_link").symlink_to(self.builder_dir, target_is_directory=True)
            (self.builder_dir / "in_tree_link").symlink_to(self.builder_dir / "healthy", target_is_directory=True)
            (self.builder_dir / ".hidden_link").symlink_to(self.builder_dir / "healthy", target_is_directory=True)
            (self.builder_dir / "broken_link").symlink_to(self.builder_dir / "missing_target", target_is_directory=True)
            (self.builder_dir / "file_link").symlink_to(plain_file, target_is_directory=False)

            with patch.object(dataset_builder.shutil, "rmtree") as rmtree, \
                 TestClient(self.app) as client:
                for name in ("escape_link", "root_link", "in_tree_link", ".hidden_link", "broken_link", "file_link"):
                    with self.subTest(symlink=name):
                        response = client.delete(f"/api/dataset_builder/{name}")
                        self.assertEqual(400, response.status_code, response.text)
                        self._assert_no_local_path_leaked(response)
                rmtree.assert_not_called()

            self.assertEqual(b"outside", outside_sentinel.read_bytes())
            self.assertEqual(healthy_before, (self.builder_dir / "healthy" / "state.json").read_bytes())
            self.assertEqual(b"keep file", plain_file.read_bytes())

    # ── #4078: Malformed samples=[123] handling across all routes ──

    def test_non_dict_sample_rows_never_500_across_list_save_meta_rows_and_generation(self):
        proj = self.builder_dir / "corrupt_rows"
        proj.mkdir()
        (proj / "state.json").write_text(
            json.dumps({"description": "warm", "global_seed": "", "samples": [123]}),
            encoding="utf-8",
        )

        with TestClient(self.app) as client, \
             patch.object(dataset_builder, "check_global_gpu_lock"), \
             patch_family((core, dataset_builder), "claim_gpu_task") as claim, \
             patch.object(dataset_builder, "reserve_background_task") as reserve:
            listed = client.get("/api/dataset_builder/list")
            self.assertEqual(200, listed.status_code, listed.text)
            by_name = {item["name"]: item for item in listed.json()}
            self.assertEqual(1, by_name["corrupt_rows"]["sample_count"])
            self.assertEqual(0, by_name["corrupt_rows"]["done_count"])
            self.assertEqual(1, by_name["healthy"]["done_count"])

            saved = client.post("/api/dataset_builder/save", json={"name": "corrupt_rows"})
            self.assertEqual(400, saved.status_code, saved.text)
            self._assert_no_local_path_leaked(saved)

            # Specifically test changing only global_seed (previously raised AttributeError on 123.get)
            meta_seed = client.post("/api/dataset_builder/update_meta", json={
                "name": "corrupt_rows", "description": "warm", "global_seed": "42",
            })
            self.assertEqual(200, meta_seed.status_code, meta_seed.text)

            meta_desc = client.post("/api/dataset_builder/update_meta", json={
                "name": "corrupt_rows", "description": "bright", "global_seed": "42",
            })
            self.assertEqual(200, meta_desc.status_code, meta_desc.text)

            status = client.get("/api/dataset_builder/status/corrupt_rows")
            self.assertEqual(200, status.status_code, status.text)

            edited = client.post("/api/dataset_builder/edit_rows", json={
                "name": "corrupt_rows",
                "expected_count": 1,
                "edits": [{"index": 0, "expected_revision": "0" * 64, "row": {"text": "fixed"}}],
            })
            self.assertEqual(409, edited.status_code, edited.text)

            gen_single = client.post("/api/dataset_builder/generate_sample", json={
                "dataset_name": "corrupt_rows", "sample_index": 0, "description": "bright", "text": "hello",
            })
            self.assertEqual(409, gen_single.status_code, gen_single.text)

            gen_batch = client.post("/api/dataset_builder/generate_batch", json={
                "name": "corrupt_rows", "description": "bright", "samples": [{"text": "hello"}],
            })
            self.assertEqual(409, gen_batch.status_code, gen_batch.text)

            claim.assert_not_called()
            reserve.assert_not_called()

            # Full row replacement recovers cleanly without AttributeError in get_merged_dataset_sample.
            replaced = client.post("/api/dataset_builder/update_rows", json={
                "name": "corrupt_rows",
                "rows": [{"text": "Recovered line.", "emotion": "calm", "seed": "1"}],
            })
            self.assertEqual(200, replaced.status_code, replaced.text)
            self.assertEqual("Recovered line.", replaced.json()["samples"][0]["text"])

    def test_save_skips_non_dict_entries_and_publishes_valid_completed_samples(self):
        proj = self.builder_dir / "mixed_rows"
        proj.mkdir()
        wav_bytes = _write_synthetic_wav(proj / "sample_000.wav")
        (proj / "state.json").write_text(
            json.dumps({
                "description": "warm",
                "global_seed": "",
                "samples": [
                    {"text": "Clean sample line.", "emotion": "calm", "status": "done"},
                    123,
                    None,
                ],
            }),
            encoding="utf-8",
        )

        with TestClient(self.app) as client:
            response = client.post("/api/dataset_builder/save", json={"name": "mixed_rows"})

        self.assertEqual(200, response.status_code, response.text)
        self.assertEqual({"status": "saved", "dataset_id": "mixed_rows", "sample_count": 1}, response.json())
        self.assertEqual(wav_bytes, (self.datasets_dir / "mixed_rows" / "ref.wav").read_bytes())
        self.assertEqual("Clean sample line.", (self.datasets_dir / "mixed_rows" / "ref_text.txt").read_text(encoding="utf-8"))

        bad_text_proj = self.builder_dir / "non_str_ref_text"
        bad_text_proj.mkdir()
        _write_synthetic_wav(bad_text_proj / "sample_000.wav")
        (bad_text_proj / "state.json").write_text(
            json.dumps({"description": "warm", "global_seed": "", "samples": [{"text": 123, "status": "done"}]}),
            encoding="utf-8",
        )
        with TestClient(self.app) as client:
            bad_save = client.post("/api/dataset_builder/save", json={"name": "non_str_ref_text"})
        self.assertEqual(200, bad_save.status_code, bad_save.text)
        self.assertEqual("", (self.datasets_dir / "non_str_ref_text" / "ref_text.txt").read_text(encoding="utf-8"))
        saved_meta = json.loads(
            (self.datasets_dir / "non_str_ref_text" / "metadata.jsonl").read_text(encoding="utf-8").strip()
        )
        self.assertEqual("", saved_meta["text"])

    # ── #4078: Corrupt state.json (null/int samples, non-dict, invalid UTF-8, non-finite JSON, depth-101/1500) ──

    def test_corrupt_and_deep_state_json_handled_consistently_without_unhandled_exceptions(self):
        payloads = [
            ("samples_null", json.dumps({"description": "v", "samples": None}).encode("utf-8")),
            ("samples_int", json.dumps({"description": "v", "samples": 5}).encode("utf-8")),
            ("non_dict_int", b"5"),
            ("non_dict_list", b"[1, 2, 3]"),
            ("non_dict_null", b"null"),
            ("invalid_utf8", b"\xff\xfe\x80\x81"),
            ("nonfinite_nan", b'{"description":NaN,"global_seed":"","samples":[]}'),
            ("nonfinite_pos_inf", b'{"description":Infinity,"global_seed":"","samples":[]}'),
            ("nonfinite_neg_inf", b'{"description":-Infinity,"global_seed":"","samples":[]}'),
            ("nonfinite_overflow", b'{"description":"v","global_seed":"","samples":[{"text":"ok","seed":1e309}]}'),
            ("nonfinite_neg_overflow", b'{"description":"v","global_seed":"","samples":[{"text":"ok","seed":-1e309}]}'),
            ("depth_101_obj", _deep_json_object(101).encode("utf-8")),
            ("depth_101_arr", ("[" * 101 + "1" + "]" * 101).encode("utf-8")),
            ("depth_1500_root", _deep_json_object(1500).encode("utf-8")),
            ("depth_1500_sample", _deep_samples_json(1500).encode("utf-8")),
        ]

        proj = self.builder_dir / "damaged"
        proj.mkdir()
        state_path = proj / "state.json"

        with TestClient(self.app) as client, \
             patch.object(dataset_builder, "check_global_gpu_lock"), \
             patch_family((core, dataset_builder), "claim_gpu_task") as claim:
            for label, raw in payloads:
                with self.subTest(case=label):
                    state_path.write_bytes(raw)

                    # GET /list degrades gracefully to 0 samples while keeping healthy siblings visible.
                    listed = client.get("/api/dataset_builder/list")
                    self.assertEqual(200, listed.status_code, f"{label} list: {listed.text}")
                    self._assert_no_local_path_leaked(listed)
                    by_name = {item["name"]: item for item in listed.json()}
                    self.assertEqual(
                        {"name": "damaged", "description": "", "sample_count": 0, "done_count": 0},
                        by_name["damaged"],
                    )
                    self.assertEqual(1, by_name["healthy"]["done_count"])

                    # Direct project routes return structured AppError (never raw RecursionError/TypeError/ValueError).
                    for route_name, resp in (
                        ("status", client.get("/api/dataset_builder/status/damaged")),
                        ("save", client.post("/api/dataset_builder/save", json={"name": "damaged"})),
                        ("update_meta", client.post("/api/dataset_builder/update_meta", json={
                            "name": "damaged", "description": "x", "global_seed": "1",
                        })),
                        ("update_rows", client.post("/api/dataset_builder/update_rows", json={
                            "name": "damaged", "rows": [{"text": "ok", "emotion": "", "seed": ""}],
                        })),
                        ("generate_sample", client.post("/api/dataset_builder/generate_sample", json={
                            "dataset_name": "damaged", "sample_index": 0, "description": "x", "text": "hi",
                        })),
                    ):
                        with self.subTest(route=route_name):
                            expected = 409 if label.startswith("depth_") else 500
                            self.assertEqual(expected, resp.status_code, f"{label} {route_name}: {resp.text}")
                            body = resp.json()
                            self.assertEqual("error.dataset.state_unreadable", body["message_key"])
                            self.assertEqual("Dataset project state could not be read", body["detail"])
                            self._assert_no_local_path_leaked(resp)

                    # Preserves damaged file bytes without silent overwrite.
                    self.assertEqual(raw, state_path.read_bytes())

            # Valid finite floats in state.json continue to load cleanly.
            state_path.write_text(
                json.dumps({"description": "finite", "global_seed": "", "samples": [
                    {"text": "Finite float.", "emotion": "calm", "seed": "", "duration": 1.5, "status": "pending"},
                ]}),
                encoding="utf-8",
            )
            finite_status = client.get("/api/dataset_builder/status/damaged")
            self.assertEqual(200, finite_status.status_code, finite_status.text)
            self.assertEqual(1.5, finite_status.json()["samples"][0]["duration"])

            claim.assert_not_called()

    def test_symlinked_and_fifo_state_and_dir_refused_without_secret_leak_or_block(self):
        if can_symlink():
            outside = self.root / "outside_proj"
            outside.mkdir()
            outside_state = outside / "state.json"
            outside_state.write_text(
                json.dumps({"description": "OUTSIDE_SECRET", "global_seed": "", "samples": []}),
                encoding="utf-8",
            )
            (self.builder_dir / "sym_dir").symlink_to(outside, target_is_directory=True)
            sym_state_dir = self.builder_dir / "sym_state"
            sym_state_dir.mkdir()
            (sym_state_dir / "state.json").symlink_to(outside_state)

            with TestClient(self.app) as client:
                listed = client.get("/api/dataset_builder/list")
                self.assertEqual(200, listed.status_code, listed.text)
                names = [item["name"] for item in listed.json()]
                self.assertNotIn("sym_dir", names)
                self.assertNotIn("sym_state", names)
                self.assertNotIn("OUTSIDE_SECRET", listed.text)

                for proj_name in ("sym_dir", "sym_state"):
                    with self.subTest(proj=proj_name):
                        status = client.get(f"/api/dataset_builder/status/{proj_name}")
                        self.assertEqual(500, status.status_code, status.text)
                        self.assertEqual("error.dataset.state_unreadable", status.json()["message_key"])
                        self.assertNotIn("OUTSIDE_SECRET", status.text)
                        self._assert_no_local_path_leaked(status)

                        saved = client.post("/api/dataset_builder/save", json={"name": proj_name})
                        self.assertEqual(500, saved.status_code, saved.text)
                        self.assertEqual("error.dataset.state_unreadable", saved.json()["message_key"])

                        meta = client.post("/api/dataset_builder/update_meta", json={
                            "name": proj_name, "description": "x", "global_seed": "",
                        })
                        self.assertEqual(500, meta.status_code, meta.text)
                        self.assertEqual("error.dataset.state_unreadable", meta.json()["message_key"])

                        fallback = dataset_builder._load_builder_state(proj_name)
                        self.assertEqual({"description": "", "global_seed": "", "samples": []}, fallback)

        if hasattr(os, "mkfifo"):
            fifo_dir = self.builder_dir / "fifo_state"
            fifo_dir.mkdir()
            os.mkfifo(fifo_dir / "state.json")
            with TestClient(self.app) as client:
                listed = client.get("/api/dataset_builder/list")
                self.assertEqual(200, listed.status_code, listed.text)
                self.assertNotIn("fifo_state", [item["name"] for item in listed.json()])

                status = client.get("/api/dataset_builder/status/fifo_state")
                self.assertEqual(500, status.status_code, status.text)
                self.assertEqual("error.dataset.state_unreadable", status.json()["message_key"])

            self.assertEqual(
                {"description": "", "global_seed": "", "samples": []},
                dataset_builder._load_builder_state("fifo_state"),
            )

        # Platform-independent check for post-open fstat non-regular refusal.
        fake_nonreg = os.stat_result((0o010600, 0, 0, 0, 0, 0, 0, 0, 0, 0))
        with patch.object(dataset_builder.os, "fstat", return_value=fake_nonreg):
            with self.assertRaises(AppError) as raised:
                dataset_builder._load_builder_state_for_generation("healthy")
            self.assertEqual("error.dataset.state_unreadable", raised.exception.message_key)

    def test_unit_helpers_handle_malformed_row_and_depth_limits(self):
        merged_from_int = dataset_builder.get_merged_dataset_sample(
            {"text": " Hello ", "emotion": "calm", "seed": "1"},
            existing=123,
        )
        self.assertEqual("Hello", merged_from_int["text"])
        self.assertEqual("pending", merged_from_int["status"])

        merged_bad_existing_text = dataset_builder.get_merged_dataset_sample(
            {"text": "Hello", "emotion": "calm", "seed": "1"},
            existing={"text": 123, "emotion": "calm", "seed": "1", "status": "done"},
        )
        self.assertEqual("pending", merged_bad_existing_text["status"])

        merged_bad_row_text = dataset_builder.get_merged_dataset_sample(
            {"text": 123, "emotion": None, "seed": ""},
        )
        self.assertEqual("", merged_bad_row_text["text"])
        self.assertEqual("", merged_bad_row_text["emotion"])

        shallow = {"a": {"b": [1, 2]}}
        self.assertFalse(dataset_builder._is_builder_state_depth_exceeded(shallow, limit=5))
        nested_dict = 1
        for _ in range(101):
            nested_dict = {"a": nested_dict}
        self.assertTrue(dataset_builder._is_builder_state_depth_exceeded(nested_dict, limit=100))
        nested_list = 1
        for _ in range(101):
            nested_list = [nested_list]
        self.assertTrue(dataset_builder._is_builder_state_depth_exceeded(nested_list, limit=100))

        # Defense-in-depth non-list samples guard when state loader is mocked.
        with patch.object(
            dataset_builder,
            "_require_existing_builder_state",
            side_effect=lambda _name: {"description": "warm", "global_seed": "", "samples": None},
        ):
            updated = dataset_builder._dataset_builder_update_rows_sync(
                dataset_builder.DatasetBuilderUpdateRowsRequest(
                    name="healthy",
                    rows=[{"text": "Replacement.", "emotion": "calm", "seed": ""}],
                )
            )
            self.assertEqual(1, updated["sample_count"])
            meta = dataset_builder._dataset_builder_update_meta_sync(
                dataset_builder.DatasetBuilderUpdateMetaRequest(
                    name="healthy", description="bright", global_seed="5",
                )
            )
            self.assertEqual([], meta["samples"])
            with self.assertRaises(HTTPException) as save_err:
                dataset_builder._dataset_builder_save_sync(dataset_builder.DatasetSaveRequest(name="healthy"))
            self.assertEqual(400, save_err.exception.status_code)


if __name__ == "__main__":
    unittest.main()
