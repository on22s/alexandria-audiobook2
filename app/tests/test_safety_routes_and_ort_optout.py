"""Regression and property tests for #4571, #4560, and #4573 Part 1."""
import errno
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

from fastapi import FastAPI, HTTPException
from fastapi.testclient import TestClient
from hypothesis import example, given, strategies as st

import tests.hypothesis_profile  # noqa: F401 - install the shared deterministic profile
import experimental_prompts
import routers.ruijerd_script_generation as rsg
import routers.voice_library as vl
from core import AppError, handle_app_error
from ruijerd_batch_script_jobs import _Step1FormatError

APP_DIR = Path(__file__).resolve().parent.parent

_NON_OBJECT_VERSIONS = st.one_of(
    st.booleans(),
    st.integers(min_value=-10**6, max_value=10**6),
    st.floats(allow_nan=False, allow_infinity=False, min_value=-1e6, max_value=1e6),
    st.text(alphabet="abc123_:", max_size=20),
    st.lists(st.integers(min_value=0, max_value=10), max_size=4),
)

_SECRET_SEGMENTS = st.text(
    alphabet="abcdefghijklmnopqrstuvwxyz0123456789_-",
    min_size=6,
    max_size=18,
)


def _make_client(router):
    app = FastAPI()
    app.add_exception_handler(AppError, handle_app_error)
    app.include_router(router)
    return TestClient(app, raise_server_exceptions=False)


class SingleBookScriptErrorSanitizationTests(unittest.TestCase):
    """Issue #4571: single-book script routes must not leak host paths in HTTP 400 details."""

    def test_dead_is_active_step1_format_error_removed(self):
        self.assertFalse(hasattr(experimental_prompts, "is_active_step1_format_error"))

    def test_single_book_generate_script_sanitizes_config_and_sizing_oserror_paths(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            secret_dir = root / "private_host_folder_4571"
            secret_cfg = secret_dir / "config.json"
            secret_book = secret_dir / "book.txt"
            (root / "state.json").write_text(
                json.dumps({"input_file_path": str(secret_book)}),
                encoding="utf-8",
            )

            with _make_client(rsg.router) as client:
                with patch.object(rsg, "DATA_DIR", str(root)), \
                     patch.object(rsg, "CONFIG_PATH", str(secret_cfg)), \
                     patch.object(rsg, "require_whole_source_generation"), \
                     patch.object(rsg, "check_global_gpu_lock"), \
                     patch.object(
                         rsg,
                         "load_app_config",
                         side_effect=PermissionError(errno.EACCES, "Permission denied", str(secret_cfg)),
                     ):
                    response = client.post("/api/generate_script", json={"start_over": True})
                    self.assertEqual(400, response.status_code, response.text)
                    detail = response.json()["detail"]
                    self.assertNotIn("private_host_folder_4571", detail)
                    self.assertNotIn(str(secret_cfg), detail)
                    self.assertIn("PermissionError", detail)

                with patch.object(rsg, "DATA_DIR", str(root)), \
                     patch.object(rsg, "SCRIPT_PATH", str(root / "annotated_script.json")), \
                     patch.object(rsg, "require_whole_source_generation"), \
                     patch.object(rsg, "check_global_gpu_lock"), \
                     patch.object(rsg, "load_app_config", return_value={}), \
                     patch.object(rsg, "_validate_saved_script_prompts"), \
                     patch.object(rsg, "get_script_sizing_settings", return_value={"segmentation": "auto"}), \
                     patch.object(rsg, "get_three_pass_admission_context", return_value=(None, None)), \
                     patch.object(
                         rsg,
                         "three_pass_refusal",
                         side_effect=FileNotFoundError(errno.ENOENT, "No such file", str(secret_book)),
                     ):
                    response = client.post("/api/generate_script", json={"start_over": True})
                    self.assertEqual(400, response.status_code, response.text)
                    detail = response.json()["detail"]
                    self.assertNotIn("private_host_folder_4571", detail)
                    self.assertNotIn(str(secret_book), detail)
                    self.assertIn("FileNotFoundError", detail)

                with patch.object(rsg, "DATA_DIR", str(root)), \
                     patch.object(rsg, "SCRIPT_PATH", str(root / "annotated_script.json")), \
                     patch.object(rsg, "require_whole_source_generation"), \
                     patch.object(rsg, "check_global_gpu_lock"), \
                     patch.object(rsg, "load_app_config", return_value={}), \
                     patch.object(rsg, "_validate_saved_script_prompts"), \
                     patch.object(rsg, "get_script_sizing_settings", return_value={"segmentation": "auto"}), \
                     patch.object(rsg, "get_three_pass_admission_context", return_value=(None, None)), \
                     patch.object(
                         rsg,
                         "three_pass_refusal",
                         side_effect=ValueError(f"Unreadable source {secret_book}: invalid input\nsecond line"),
                     ):
                    response = client.post("/api/generate_script", json={"start_over": True})
                    self.assertEqual(400, response.status_code, response.text)
                    detail = response.json()["detail"]
                    self.assertNotIn("private_host_folder_4571", detail)
                    self.assertNotIn(str(secret_book), detail)
                    self.assertNotIn("second line", detail)
                    self.assertIn("invalid input", detail)

    def test_single_book_preflight_sanitizes_oserror_paths(self):
        with tempfile.TemporaryDirectory() as tmp:
            secret_path = os.path.join(tmp, "private_preflight_dir", "book.txt")
            with _make_client(rsg.router) as client, patch.object(
                rsg,
                "start_book_preflight",
                side_effect=PermissionError(errno.EACCES, "Permission denied", secret_path),
            ):
                response = client.post("/api/generate_script/preflight", json={})
                self.assertEqual(400, response.status_code, response.text)
                detail = response.json()["detail"]
                self.assertNotIn("private_preflight_dir", detail)
                self.assertIn("PermissionError", detail)

    def test_step1_format_error_still_translates_to_localized_brace_error(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            book = root / "book.txt"
            (root / "state.json").write_text(
                json.dumps({"input_file_path": str(book)}),
                encoding="utf-8",
            )
            bad_config = {
                "prompts": {
                    "pass1_preset": "custom_bad",
                    "pass1_prompt_presets": [
                        {
                            "name": "custom_bad",
                            "user_prompt": "Break {chunk.missing}",
                        }
                    ],
                },
                "generation": {"three_pass_segmentation": "auto"},
            }
            with _make_client(rsg.router) as client, \
                 patch.object(rsg, "DATA_DIR", str(root)), \
                 patch.object(rsg, "SCRIPT_PATH", str(root / "annotated_script.json")), \
                 patch.object(rsg, "require_whole_source_generation"), \
                 patch.object(rsg, "check_global_gpu_lock"), \
                 patch.object(rsg, "load_app_config", return_value=bad_config), \
                 patch.object(rsg, "_validate_saved_script_prompts"), \
                 patch.object(rsg, "get_script_sizing_settings", return_value={"segmentation": "auto"}), \
                 patch.object(rsg, "get_three_pass_admission_context", return_value=(None, None)), \
                 patch.object(rsg, "three_pass_refusal", side_effect=_Step1FormatError("bad lookup")):
                response = client.post("/api/generate_script", json={"start_over": True})
                self.assertEqual(400, response.status_code, response.text)
                body = response.json()
                self.assertEqual("error.prompts.saved_unescaped_braces", body.get("message_key"))

    def test_recovery_narrator_source_oserror_sanitizes_host_path(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            secret_book = root / "private_recovery_folder" / "book.txt"
            (root / "state.json").write_text(
                json.dumps({"input_file_path": str(secret_book)}),
                encoding="utf-8",
            )
            with patch.object(rsg, "DATA_DIR", str(root)), \
                 patch.object(rsg, "SCRIPT_PATH", str(root / "annotated_script.json")), \
                 patch.object(rsg, "require_whole_source_generation"), \
                 patch.object(rsg, "check_global_gpu_lock"), \
                 patch.object(rsg, "get_fenced_recovery_status", return_value=None), \
                 patch.object(rsg, "_load_recovery_receipt", return_value=None), \
                 patch.object(rsg, "get_recovery_state", return_value={"input_file_path": str(secret_book)}), \
                 patch.object(rsg, "get_script_recovery_manifest", return_value=None), \
                 patch.object(rsg, "get_current_generation_checkpoint", return_value=None), \
                 patch.object(rsg, "get_saved_source_proof", return_value=None), \
                 patch.object(rsg, "get_active_reasoning_effort", return_value=None), \
                 patch.object(
                     rsg,
                     "_read_and_validate_batch_script_source",
                     side_effect=PermissionError(errno.EACCES, "Permission denied", str(secret_book)),
                 ):
                with self.assertRaises(HTTPException) as caught:
                    rsg.start_script_generation(
                        None,
                        str(secret_book),
                        rsg.GenerateScriptRequest(first_person_narrator="ALICE"),
                        require_recovery=True,
                    )
                self.assertEqual(400, caught.exception.status_code)
                self.assertNotIn("private_recovery_folder", str(caught.exception.detail))
                self.assertIn("PermissionError", str(caught.exception.detail))

    @given(secret_segment=_SECRET_SEGMENTS, is_oserror=st.booleans())
    @example(secret_segment="host_secret_dir", is_oserror=True)
    @example(secret_segment="host_secret_dir", is_oserror=False)
    @example(secret_segment="privat", is_oserror=False)
    def test_start_script_generation_never_leaks_host_directory_segments(self, secret_segment, is_oserror):
        host_path = f"/srv/{secret_segment}/private_file.json"
        exc = (
            PermissionError(errno.EACCES, "Permission denied", host_path)
            if is_oserror
            else ValueError(f"Failed reading {host_path}: malformed payload")
        )
        with patch.object(rsg, "require_whole_source_generation"), \
             patch.object(rsg, "check_global_gpu_lock"), \
             patch.object(rsg, "safe_load_json", return_value={}), \
             patch.object(rsg, "load_app_config", side_effect=exc):
            with self.assertRaises(HTTPException) as caught:
                rsg.start_script_generation(None, host_path, None)
            self.assertEqual(400, caught.exception.status_code)
            # A folder can also be part of the visible basename or the error text.
            expected = ("PermissionError (Permission denied)" if is_oserror
                        else "Failed reading private_file.json: malformed payload")
            self.assertEqual(expected, str(caught.exception.detail))


class VoiceLibrarySaveValidationTests(unittest.TestCase):
    """Issue #4560: POST /api/voice_library/save returns HTTP 400 on non-object versions."""

    def _run_save(self, root: Path, voice_config: dict, characters: list[str]):
        script_path = root / "annotated_script.json"
        vc_path = root / "voice_config.json"
        lib_path = root / "voice_library.json"
        script_path.write_text(
            json.dumps([{"speaker": name, "text": "Synthetic line."} for name in characters]),
            encoding="utf-8",
        )
        vc_path.write_text(json.dumps(voice_config), encoding="utf-8")
        lib_path.write_text(json.dumps({"casts": {"Series": {"members": {}}}, "shared": {}}), encoding="utf-8")
        before_lib = lib_path.read_bytes()
        before_vc = vc_path.read_bytes()
        with _make_client(vl.router) as client, \
             patch.object(vl, "VOICE_CONFIG_PATH", str(vc_path)), \
             patch.object(vl, "SCRIPT_PATH", str(script_path)), \
             patch.object(vl, "VOICE_LIBRARY_PATH", str(lib_path)), \
             patch.object(vl, "get_active_book_id", return_value="book_1"), \
             patch("core.VOICE_LIBRARY_PATH", str(lib_path)), \
             patch("core.SCRIPT_PATH", str(script_path)):
            response = client.post(
                "/api/voice_library/save",
                json={"cast": "Series", "characters": characters},
            )
        return response, before_lib, lib_path.read_bytes(), before_vc, vc_path.read_bytes()

    def test_save_refuses_scalar_and_list_versions_with_http_400_without_partial_writes(self):
        for bad_versions in (5, 0, False, True, "", "bad", [], [1]):
            with self.subTest(versions=bad_versions), tempfile.TemporaryDirectory() as tmp:
                voice_config = {
                    "BEN": {"type": "custom", "voice": "Ryan"},
                    "ALICE": {"type": "custom", "voice": "Serena", "versions": bad_versions},
                }
                response, before_lib, after_lib, before_vc, after_vc = self._run_save(
                    Path(tmp), voice_config, ["BEN", "ALICE"]
                )
                self.assertEqual(400, response.status_code, response.text)
                self.assertIn("ALICE", response.json()["detail"])
                self.assertEqual(before_lib, after_lib)
                self.assertEqual(before_vc, after_vc)

    def test_save_accepts_absent_null_and_dict_versions(self):
        valid_cases = (
            {"type": "custom", "voice": "Serena"},
            {"type": "custom", "voice": "Serena", "versions": None},
            {
                "type": "custom",
                "voice": "Serena",
                "versions": {"calm": {"type": "custom", "voice": "Vivian"}},
            },
        )
        for card in valid_cases:
            with self.subTest(versions=card.get("versions")), tempfile.TemporaryDirectory() as tmp:
                response, _before_lib, after_lib, _before_vc, _after_vc = self._run_save(
                    Path(tmp), {"ALICE": card}, ["ALICE"]
                )
                self.assertEqual(200, response.status_code, response.text)
                saved_lib = json.loads(after_lib.decode("utf-8"))
                self.assertIn("alice", saved_lib["casts"]["Series"]["members"])

    @given(bad_versions=_NON_OBJECT_VERSIONS)
    @example(bad_versions=5)
    @example(bad_versions=False)
    @example(bad_versions=[])
    @example(bad_versions="bad")
    def test_non_object_versions_always_return_http_400_and_leave_library_unchanged(self, bad_versions):
        with tempfile.TemporaryDirectory() as tmp:
            response, before_lib, after_lib, before_vc, after_vc = self._run_save(
                Path(tmp),
                {"ALICE": {"type": "custom", "voice": "Serena", "versions": bad_versions}},
                ["ALICE"],
            )
            self.assertEqual(400, response.status_code, response.text)
            self.assertEqual(before_lib, after_lib)
            self.assertEqual(before_vc, after_vc)


class OnnxRuntimeTelemetryOptOutTests(unittest.TestCase):
    """Issue #4573 Part 1: app startup and release/snapshot scripts default ORT_DISABLE_TELEMETRY=1."""

    _TARGET_MODULES = (
        "app",
        "update_test_inventory",
        "verify_release",
        "update_api_contract_snapshots",
        "update_readme_api_reference",
    )

    def _clean_env(self, inherited: str | None, data_dir: str) -> dict[str, str]:
        env = {k: v for k, v in os.environ.items() if k != "ORT_DISABLE_TELEMETRY"}
        env["ALEXANDRIA_DATA_DIR"] = data_dir
        if inherited is not None:
            env["ORT_DISABLE_TELEMETRY"] = inherited
        return env

    def test_startup_and_release_scripts_opt_out_before_onnxruntime_import(self):
        probe = (
            "import json, os, subprocess, sys; "
            "mod = sys.argv[1]; "
            "__import__(mod); "
            "child = subprocess.run([sys.executable, '-c', "
            "\"import os; print(os.environ.get('ORT_DISABLE_TELEMETRY', ''))\"], "
            "capture_output=True, text=True, check=True); "
            "print(json.dumps({'value': os.environ.get('ORT_DISABLE_TELEMETRY'), "
            "'child': child.stdout.strip(), 'ort_loaded': 'onnxruntime' in sys.modules}))"
        )
        with tempfile.TemporaryDirectory() as tmp:
            for module_name in self._TARGET_MODULES:
                with self.subTest(module=module_name, inherited=None):
                    result = subprocess.run(
                        [sys.executable, "-c", probe, module_name],
                        cwd=APP_DIR,
                        env=self._clean_env(None, tmp),
                        capture_output=True,
                        text=True,
                        timeout=120,
                    )
                    self.assertEqual(0, result.returncode, result.stderr)
                    payload = json.loads(result.stdout.strip().splitlines()[-1])
                    self.assertEqual("1", payload["value"])
                    self.assertEqual("1", payload["child"])
                    self.assertFalse(payload["ort_loaded"])

                with self.subTest(module=module_name, inherited="0"):
                    result = subprocess.run(
                        [sys.executable, "-c", probe, module_name],
                        cwd=APP_DIR,
                        env=self._clean_env("0", tmp),
                        capture_output=True,
                        text=True,
                        timeout=120,
                    )
                    self.assertEqual(0, result.returncode, result.stderr)
                    payload = json.loads(result.stdout.strip().splitlines()[-1])
                    self.assertEqual("0", payload["value"])
                    self.assertEqual("0", payload["child"])

    def test_release_script_main_reapplies_default_if_unset_after_import(self):
        probe = (
            "import os, sys; "
            "mod = __import__(sys.argv[1]); "
            "os.environ.pop('ORT_DISABLE_TELEMETRY', None); "
            "sys.argv = [sys.argv[1] + '.py', '--help']; "
            "\ntry:\n mod.main()\nexcept SystemExit:\n pass\n"
            "print(os.environ.get('ORT_DISABLE_TELEMETRY', ''))"
        )
        with tempfile.TemporaryDirectory() as tmp:
            for module_name in (
                "update_test_inventory",
                "verify_release",
                "update_api_contract_snapshots",
                "update_readme_api_reference",
            ):
                with self.subTest(module=module_name):
                    result = subprocess.run(
                        [sys.executable, "-c", probe, module_name],
                        cwd=APP_DIR,
                        env=self._clean_env(None, tmp),
                        capture_output=True,
                        text=True,
                        timeout=120,
                    )
                    self.assertEqual(0, result.returncode, result.stderr)
                    self.assertEqual("1", result.stdout.strip().splitlines()[-1])


if __name__ == "__main__":
    unittest.main()
