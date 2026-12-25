"""Regression tests for Voice Lab HTTP 400 path redaction (#4032)."""
from contextlib import ExitStack
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

from fastapi import FastAPI, HTTPException
from fastapi.testclient import TestClient

import core
from routers import voicelab


_ABS_HOST_PATH_RE = re.compile(
    r"(?:(?<!\w)/(?:var|tmp|home|Users|etc|opt|srv|mnt|root|private)/|[A-Za-z]:[\\/]|\\\\[^\\\s]+\\)"
)


class VoiceLabErrorPathRedactionTests(unittest.TestCase):
    def setUp(self):
        self.stack = ExitStack()
        self.addCleanup(self.stack.close)
        self.root = Path(self.stack.enter_context(tempfile.TemporaryDirectory(prefix="vl_redact_")))
        self.uploads = self.root / "uploads"
        self.uploads.mkdir()
        self.valid_zips = self.root / "external_zips"
        self.valid_zips.mkdir()
        self.config_path = self.root / "voicelab_config.json"
        self.default_zips = self.root / "zips2"
        self.cfg = {
            "rocm_python": "",
            "profiler_model": "",
            "zips_dir": str(self.default_zips),
            "epub_dirs": [],
        }
        self.config_path.write_text(json.dumps(self.cfg), encoding="utf-8")
        self.stack.enter_context(patch.object(core, "_VOICELAB_FORBIDDEN_DIRS", [str(self.uploads)]))
        self.stack.enter_context(patch.object(voicelab, "DATA_DIR", str(self.root)))
        self.stack.enter_context(patch.object(voicelab, "VOICELAB_CONFIG_PATH", str(self.config_path)))
        self.stack.enter_context(
            patch.dict(voicelab.VOICELAB_DEFAULTS, {"zips_dir": str(self.default_zips)})
        )
        self.stack.enter_context(
            patch.object(
                voicelab,
                "_load_voicelab_config",
                side_effect=lambda: json.loads(self.config_path.read_text(encoding="utf-8")),
            )
        )
        app = FastAPI()
        app.include_router(voicelab.router)
        self.client = self.stack.enter_context(TestClient(app))

    def assertNoHostPathLeak(self, text: str, *forbidden_fragments: str):
        self.assertNotIn(str(self.root), text)
        self.assertNotIn(os.path.realpath(str(self.root)), text)
        self.assertIsNone(_ABS_HOST_PATH_RE.search(text), f"Leaked absolute path in: {text!r}")
        for fragment in forbidden_fragments:
            self.assertNotIn(fragment, text)

    def test_safe_path_label_handles_posix_windows_unc_and_degenerate_inputs(self):
        synthetic_home = "/".join(("", "home", "synthetic"))
        cases = (
            ("/var/tmp/secret/nonexistent_rel_xyz", "zips_dir", "nonexistent_rel_xyz"),
            (f"{synthetic_home}/nested/zips2/", "zips_dir", "zips2"),
            (f"{synthetic_home}/nested/zips2///", "zips_dir", "zips2"),
            ("/", "zips_dir", "zips_dir"),
            ("C:\\Users\\synthetic\\models\\qwen.gguf", "profiler_model", "qwen.gguf"),
            ("C:\\Users\\synthetic\\zips2\\", "zips_dir", "zips2"),
            ("C:\\", "zips_dir", "zips_dir"),
            ("C:", "zips_dir", "zips_dir"),
            ("C:missing.gguf", "profiler_model", "missing.gguf"),
            ("/var/tmp/data/C:\\Users\\synthetic\\missing.gguf", "profiler_model", "missing.gguf"),
            ("/var/tmp/data/C:\\", "zips_dir", "zips_dir"),
            ("/var/tmp/data/C:missing.gguf", "profiler_model", "missing.gguf"),
            ("\\\\server\\share", "zips_dir", "zips_dir"),
            ("\\\\server\\share\\", "zips_dir", "zips_dir"),
            ("\\\\server\\share\\zips2", "zips_dir", "zips2"),
            ("\\\\server\\share\\zips2\\", "zips_dir", "zips2"),
            ("\\\\?\\C:\\Users\\synthetic\\m.gguf", "profiler_model", "m.gguf"),
            ("..", "zips_dir", "zips_dir"),
            (".", "zips_dir", "zips_dir"),
            ("nested/..", "zips_dir", "zips_dir"),
            ("", "zips_dir", "zips_dir"),
            ("   ", "zips_dir", "zips_dir"),
            (f"{synthetic_home}/   /", "zips_dir", "zips_dir"),
            (f"{synthetic_home}/bad\nname", "zips_dir", "zips_dir"),
            (f"{synthetic_home}/ghp_1234567890abcdef1234567890abcdef", "zips_dir", "zips_dir"),
        )
        for raw, fallback, expected in cases:
            with self.subTest(raw=raw):
                self.assertEqual(expected, core._get_safe_voicelab_path_label(raw, fallback))

    def test_validate_voicelab_path_omits_full_forbidden_directory_path(self):
        nested = str(self.uploads / "sub" / "evil.py")
        with self.assertRaises(HTTPException) as ctx:
            core._validate_voicelab_path(nested, "rocm_python")
        self.assertEqual(400, ctx.exception.status_code)
        detail = ctx.exception.detail
        self.assertIn("rocm_python", detail)
        self.assertIn("cannot be inside uploads", detail)
        self.assertNoHostPathLeak(detail)

        with patch.object(core, "_VOICELAB_FORBIDDEN_DIRS", ["/"]):
            with self.assertRaises(HTTPException) as root_ctx:
                core._validate_voicelab_path("/tmp/anything", "zips_dir")
        self.assertEqual(400, root_ctx.exception.status_code)
        self.assertIn("zips_dir cannot be inside a restricted app directory", root_ctx.exception.detail)
        self.assertNotIn("inside / ", root_ctx.exception.detail)

        # Valid path outside forbidden directories still passes.
        core._validate_voicelab_path(str(self.valid_zips), "zips_dir")

    def test_inspect_redacts_paths_across_relative_posix_windows_and_forbidden_inputs(self):
        cases = (
            ("default_missing", {}, "Folder not found: zips2", ()),
            ("relative_missing", {"zips_dir": "nonexistent_rel_xyz"}, "Folder not found: nonexistent_rel_xyz", ()),
            (
                "abs_posix_missing",
                {"zips_dir": str(self.root / "private_parent" / "missing_dir") + "/"},
                "Folder not found: missing_dir",
                ("private_parent",),
            ),
            (
                "windows_missing",
                {"zips_dir": "C:\\Users\\synthetic_home\\datasets\\missing_win\\"},
                "Folder not found: missing_win",
                ("synthetic_home", "Users", "C:\\"),
            ),
            (
                "windows_root_missing",
                {"zips_dir": "C:\\"},
                "Folder not found: zips_dir",
                ("C:\\",),
            ),
            (
                "unc_share_missing",
                {"zips_dir": "\\\\internal-host\\secret-share"},
                "Folder not found: zips_dir",
                ("internal-host", "secret-share"),
            ),
            (
                "forbidden_relative",
                {"zips_dir": "uploads"},
                "zips_dir cannot be inside uploads",
                (),
            ),
            (
                "forbidden_abs",
                {"zips_dir": str(self.uploads / "nested")},
                "zips_dir cannot be inside uploads",
                ("nested",),
            ),
        )
        for label, params, expected_substring, extra_forbidden in cases:
            with self.subTest(case=label):
                response = self.client.get("/api/voicelab/inspect", params=params)
                self.assertEqual(400, response.status_code, response.text)
                detail = response.json()["detail"]
                self.assertIn(expected_substring, detail)
                self.assertNoHostPathLeak(detail, *extra_forbidden)

        # Traversal query when target does not exist must not reveal host parent dir name.
        missing_parent = self.root / "secret_parent_name" / "child_data"
        with patch.object(voicelab, "DATA_DIR", str(missing_parent)):
            response = self.client.get("/api/voicelab/inspect", params={"zips_dir": ".."})
        self.assertEqual(400, response.status_code, response.text)
        self.assertEqual("Folder not found: zips_dir", response.json()["detail"])
        self.assertNoHostPathLeak(response.json()["detail"], "secret_parent_name", "child_data")

        # Valid directory still succeeds.
        ok = self.client.get("/api/voicelab/inspect", params={"zips_dir": str(self.valid_zips)})
        self.assertEqual(200, ok.status_code, ok.text)
        self.assertEqual(0, ok.json()["narrator_count"])

    def test_config_post_and_get_redact_paths_and_preserve_valid_saves(self):
        bad_payloads = (
            (
                "missing_posix_python",
                {"rocm_python": str(self.root / "private_env" / "bin" / "missing_py")},
                "rocm_python must be an existing, executable file: missing_py",
                ("private_env",),
            ),
            (
                "missing_windows_python",
                {"rocm_python": "C:\\Users\\synthetic_home\\venv\\python.exe"},
                "rocm_python must be an existing, executable file: python.exe",
                ("synthetic_home", "Users", "C:\\"),
            ),
            (
                "degenerate_root_python",
                {"rocm_python": "/"},
                "rocm_python must be an existing, executable file: rocm_python",
                (),
            ),
            (
                "missing_posix_model",
                {"profiler_model": str(self.root / "private_models" / "missing.gguf")},
                "profiler_model must be an existing file: missing.gguf",
                ("private_models",),
            ),
            (
                "missing_windows_model",
                {"profiler_model": "D:\\PrivateModels\\qwen.gguf"},
                "profiler_model must be an existing file: qwen.gguf",
                ("PrivateModels", "D:\\"),
            ),
            (
                "degenerate_windows_model",
                {"profiler_model": "C:\\"},
                "profiler_model must be an existing file: profiler_model",
                ("C:\\",),
            ),
            (
                "forbidden_zips_dir",
                {"zips_dir": str(self.uploads)},
                "zips_dir cannot be inside uploads",
                (),
            ),
            (
                "forbidden_epub_dirs",
                {"epub_dirs": [str(self.uploads / "books")]},
                "epub_dirs cannot be inside uploads",
                ("books",),
            ),
        )
        for label, payload, expected, extra_forbidden in bad_payloads:
            with self.subTest(case=label):
                response = self.client.post("/api/voicelab/config", json=payload)
                self.assertEqual(400, response.status_code, response.text)
                detail = response.json()["detail"]
                self.assertIn(expected, detail)
                self.assertNoHostPathLeak(detail, *extra_forbidden)

        # GET /api/voicelab/config rejects forbidden configured paths without leaking host paths.
        self.config_path.write_text(json.dumps({**self.cfg, "zips_dir": str(self.uploads)}), encoding="utf-8")
        bad_get = self.client.get("/api/voicelab/config")
        self.assertEqual(400, bad_get.status_code, bad_get.text)
        self.assertIn("zips_dir cannot be inside uploads", bad_get.json()["detail"])
        self.assertNoHostPathLeak(bad_get.json()["detail"])

        # GET /api/voicelab/config also scrubs profiler_errors from subprocess stderr / OSError.
        self.config_path.write_text(
            json.dumps({**self.cfg, "zips_dir": str(self.valid_zips), "rocm_python": sys.executable}),
            encoding="utf-8",
        )
        secret_script = str(self.root / "private_checkout" / "voice_profiler.py")
        fake_fail = subprocess.CompletedProcess(
            [sys.executable], 1, stdout="", stderr=f"ImportError loading {secret_script}"
        )
        with patch.object(voicelab.subprocess, "run", return_value=fake_fail):
            cfg_resp = self.client.get("/api/voicelab/config")
        self.assertEqual(200, cfg_resp.status_code, cfg_resp.text)
        self.assertEqual(1, len(cfg_resp.json()["profiler_errors"]))
        err_text = cfg_resp.json()["profiler_errors"][0]
        self.assertIn("voice_profiler.py", err_text)
        self.assertNoHostPathLeak(err_text, "private_checkout")

        # Valid save still succeeds.
        ok = self.client.post("/api/voicelab/config", json={"zips_dir": str(self.valid_zips), "epub_dirs": []})
        self.assertEqual(200, ok.status_code, ok.text)
        self.assertEqual("saved", ok.json()["status"])

    def test_preflight_and_start_redact_forbidden_paths_and_profiler_errors(self):
        for endpoint in ("preflight", "start"):
            for payload, field in (
                ({"stages": ["name"], "zips_dir": str(self.uploads)}, "zips_dir"),
                ({"stages": ["name"], "profiler_model": str(self.uploads / "bad.gguf")}, "profiler_model"),
            ):
                with self.subTest(endpoint=endpoint, field=field):
                    response = self.client.post(f"/api/voicelab/{endpoint}", json=payload)
                    self.assertEqual(400, response.status_code, response.text)
                    detail = response.json()["detail"]
                    self.assertIn(f"{field} cannot be inside uploads", detail)
                    self.assertNoHostPathLeak(detail)

        # Profiler OSError and stderr surfaced via /preflight blockers and /start 400 detail.
        model_file = self.valid_zips / "model.gguf"
        model_file.write_bytes(b"gguf")
        self.config_path.write_text(
            json.dumps({
                "rocm_python": sys.executable,
                "profiler_model": str(model_file),
                "zips_dir": str(self.valid_zips),
                "epub_dirs": [],
            }),
            encoding="utf-8",
        )
        secret_bin = str(self.root / "private_bin" / "rocm_python")
        probe_ok = {
            "python": "3.10.0",
            "torch": "2.7",
            "hip": None,
            "cuda_available": True,
            "device_index_ok": True,
            "mps_available": False,
            "gpu": "Test GPU",
            "vram": [12 * 1024**3, 16 * 1024**3],
            "deps": {"llama_cpp": True},
        }
        with patch.object(voicelab, "_probe_voicelab_interpreter", return_value=probe_ok), \
             patch.object(
                 voicelab.subprocess,
                 "run",
                 side_effect=FileNotFoundError(2, "No such file or directory", secret_bin),
             ):
            pre = self.client.post("/api/voicelab/preflight", json={"stages": ["profile"]})
            self.assertEqual(200, pre.status_code, pre.text)
            pre_body = pre.json()
            self.assertFalse(pre_body["ready"])
            blocker_text = " ".join(item["message"] for item in pre_body["blockers"])
            self.assertIn("Voice profiler preflight could not start:", blocker_text)
            self.assertIn("FileNotFoundError", blocker_text)
            self.assertNoHostPathLeak(blocker_text, "private_bin")

            start = self.client.post(
                "/api/voicelab/start",
                json={"stages": ["profile"], "preflight_id": pre_body["preflight_id"]},
            )
            self.assertEqual(400, start.status_code, start.text)
            self.assertIn("Voice profiler preflight could not start:", start.json()["detail"])
            self.assertNoHostPathLeak(start.json()["detail"], "private_bin")

        # Valid preflight control still returns ready=True.
        ok = self.client.post("/api/voicelab/preflight", json={"stages": ["name"], "zips_dir": str(self.valid_zips)})
        self.assertEqual(200, ok.status_code, ok.text)
        self.assertTrue(ok.json()["ready"])

    def test_revalidate_voicelab_runtime_redacts_all_four_error_paths(self):
        missing_py = str(self.root / "private_env" / "missing_python")
        missing_model = str(self.root / "private_models" / "missing_model.gguf")
        missing_zips = str(self.root / "private_zips" / "missing_root")
        win_missing_py = "C:\\Users\\synthetic_home\\env\\python.exe"

        checks = (
            (
                "missing_rocm_posix",
                (str(self.valid_zips), missing_py, "", ["train"]),
                "ROCm interpreter not found or not executable: missing_python",
                ("private_env",),
            ),
            (
                "missing_rocm_windows",
                (str(self.valid_zips), win_missing_py, "", ["train"]),
                "ROCm interpreter not found or not executable: python.exe",
                ("synthetic_home", "C:\\"),
            ),
            (
                "missing_model",
                (str(self.valid_zips), sys.executable, missing_model, ["profile"]),
                "profiler_model not found: missing_model.gguf",
                ("private_models",),
            ),
            (
                "missing_zips",
                (missing_zips, sys.executable, "", ["dedup"]),
                "Input folder not found: missing_root",
                ("private_zips",),
            ),
            (
                "missing_deduped",
                (str(self.valid_zips), sys.executable, "", ["train"]),
                "No _deduped folder in external_zips; run dedup first.",
                (),
            ),
            (
                "forbidden_zips",
                (str(self.uploads), sys.executable, "", ["dedup"]),
                "zips_dir cannot be inside uploads",
                (),
            ),
        )
        for label, args, expected, extra_forbidden in checks:
            with self.subTest(case=label):
                err = voicelab._revalidate_voicelab_runtime(*args)
                self.assertIsNotNone(err)
                self.assertEqual(400, err.status_code)
                self.assertIn(expected, err.detail)
                self.assertNoHostPathLeak(err.detail, *extra_forbidden)

    def test_run_profiler_preflight_scrubs_oserror_stderr_and_report_paths(self):
        secret_py = str(self.root / "private_bin" / "python")
        with patch.object(
            voicelab.subprocess,
            "run",
            side_effect=PermissionError(13, "Permission denied", secret_py),
        ):
            with self.assertRaises(HTTPException) as ctx:
                voicelab._run_profiler_preflight([secret_py], {})
        self.assertEqual(400, ctx.exception.status_code)
        self.assertIn("PermissionError", ctx.exception.detail)
        self.assertNoHostPathLeak(ctx.exception.detail, "private_bin")

        win_stderr = (
            "Traceback (most recent call last):\n"
            "  File 'C:\\Users\\synthetic_home\\repo\\voice_profiler.py', line 5\n"
            f"OSError: cannot open {self.root}/private_dir/file.gguf"
        )
        fake_stderr = subprocess.CompletedProcess([sys.executable], 1, stdout="", stderr=win_stderr)
        with patch.object(voicelab.subprocess, "run", return_value=fake_stderr):
            with self.assertRaises(HTTPException) as ctx:
                voicelab._run_profiler_preflight([sys.executable], {})
        self.assertEqual(400, ctx.exception.status_code)
        self.assertIn("voice_profiler.py", ctx.exception.detail)
        self.assertIn("file.gguf", ctx.exception.detail)
        self.assertNoHostPathLeak(ctx.exception.detail, "synthetic_home", "private_dir", "C:\\")

        report_payload = json.dumps({
            "status": "failed",
            "errors": [f"unreadable path: {self.root}/private_dir/manifest.json"],
        })
        fake_report = subprocess.CompletedProcess([sys.executable], 1, stdout=report_payload + "\n", stderr="")
        with patch.object(voicelab.subprocess, "run", return_value=fake_report):
            with self.assertRaises(HTTPException) as ctx:
                voicelab._run_profiler_preflight([sys.executable], {})
        self.assertEqual(400, ctx.exception.status_code)
        self.assertIn("manifest.json", ctx.exception.detail)
        self.assertNoHostPathLeak(ctx.exception.detail, "private_dir")


if __name__ == "__main__":
    unittest.main()
