"""Security tests for benchmark SSH/SCP option injection and remote staging paths (#4141)."""

import hashlib
import json
import os
from pathlib import Path
import posixpath
import shlex
import subprocess
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from hypothesis import example, given, strategies as st

import benchmark_execution as execution
import benchmark_remote_execution as remote_execution
import benchmark_runner as runner
import benchmark_validation as validation
from tests import hypothesis_profile  # noqa: F401


_BAD_SSH_ALIASES = (
    "",
    "-",
    "-oProxyCommand=id",
    "-Jjump",
    "--help",
    " tnr-0",
    "tnr-0 ",
    "tnr 0",
    "tnr\t0",
    "tnr\n0",
    "tnr-0\n",
    "tnr\r0",
    "tnr\x000",
    "tnr\x070",
    "tnr\x7f0",
    "ｔｎｒ-０",
    "tnr－0",
    "α.local",
    "tnr\u00850",
    "tnr:22",
    "ssh://tnr-0",
    "user@tnr-0",
    "tnr/0",
    "tnr\\0",
    "tnr;id",
    "tnr*0",
    ".hidden",
    "..",
    "a" * 256,
    None,
    123,
    True,
    ["tnr-0"],
)

_VALID_SSH_ALIASES = (
    "tnr-0",
    "fixture-host",
    "aa2-thunder",
    "10.0.0.1",
    "my_host.example.com",
    "a" * 255,
)


class BenchmarkSshAndScpSafetyTests(unittest.TestCase):
    def test_ssh_alias_validator_accepts_valid_and_rejects_injectable_aliases(self):
        for alias in _VALID_SSH_ALIASES:
            with self.subTest(valid=alias):
                self.assertEqual(alias, validation.validate_benchmark_ssh_alias(alias))
                cmd = runner.get_remote_benchmark_command(alias, ["echo", "ok"])
                self.assertEqual(["ssh", "--", alias, "echo ok"], cmd)

        for bad in _BAD_SSH_ALIASES:
            with self.subTest(bad=bad):
                with self.assertRaises(ValueError):
                    validation.validate_benchmark_ssh_alias(bad)
                with self.assertRaises(ValueError):
                    runner.get_remote_benchmark_command(bad, ["echo", "ok"])
                with self.assertRaises(ValueError):
                    runner.get_remote_copy_command("/tmp/src.wav", bad, "/tmp/dst.wav")

        with self.assertRaisesRegex(ValueError, r"Host name from ~/\.ssh/config, without user@ or a port"):
            validation.validate_benchmark_ssh_alias("user@tnr-0")

    def test_get_remote_benchmark_command_rejects_bad_arguments(self):
        for bad_args in ([], (), "echo ok", [123], ["echo", "a\x00b"], None):
            with self.subTest(bad_args=bad_args):
                with self.assertRaises(ValueError):
                    runner.get_remote_benchmark_command("tnr-0", bad_args)

    def test_get_remote_copy_command_adds_double_dash_and_disambiguates_local_paths(self):
        self.assertEqual(
            ["scp", "--", "/tmp/sample.wav", "tnr-0:/tmp/alexandria-export-abc/sample.wav"],
            runner.get_remote_copy_command(
                "/tmp/sample.wav", "tnr-0", "/tmp/alexandria-export-abc/sample.wav"
            ),
        )
        # Leading-dash and relative colon-before-slash local paths are disambiguated with "./".
        self.assertEqual(
            ["scp", "--", "./-oProxyCommand=id", "tnr-0:/tmp/dst.wav"],
            runner.get_remote_copy_command("-oProxyCommand=id", "tnr-0", "/tmp/dst.wav"),
        )
        self.assertEqual(
            ["scp", "--", "./attacker:file.wav", "tnr-0:/tmp/dst.wav"],
            runner.get_remote_copy_command("attacker:file.wav", "tnr-0", "/tmp/dst.wav"),
        )
        # Windows drive paths, POSIX absolute paths, and sub/a:b paths keep their form.
        self.assertEqual(
            ["scp", "--", "/tmp/a:b.wav", "tnr-0:/tmp/dst.wav"],
            runner.get_remote_copy_command("/tmp/a:b.wav", "tnr-0", "/tmp/dst.wav"),
        )
        self.assertEqual(
            ["scp", "--", "dataset/a:b.wav", "tnr-0:/tmp/dst.wav"],
            runner.get_remote_copy_command("dataset/a:b.wav", "tnr-0", "/tmp/dst.wav"),
        )
        # Single-letter colon prefixes and backslash-colon relative paths must be disambiguated on POSIX.
        with patch.object(runner, "os", SimpleNamespace(path=SimpleNamespace(sep="/"))):
            for rel_colon in ("a:b.wav", "C:file.wav", r"C:\file.wav", r"dir\a:b.wav", r"\a:b.wav"):
                with self.subTest(posix_rel=rel_colon):
                    self.assertEqual(
                        ["scp", "--", "./" + rel_colon, "tnr-0:/tmp/dst.wav"],
                        runner.get_remote_copy_command(rel_colon, "tnr-0", "/tmp/dst.wav"),
                    )
        with patch.object(runner, "os", SimpleNamespace(path=SimpleNamespace(sep="\\"))):
            for win_local in ("C:file.wav", r"C:\synthetic\dataset\nested/audio.wav", r"dir\a:b.wav"):
                with self.subTest(win_local=win_local):
                    self.assertEqual(
                        ["scp", "--", win_local, "tnr-0:/tmp/dst.wav"],
                        runner.get_remote_copy_command(win_local, "tnr-0", "/tmp/dst.wav"),
                    )

        for bad_local in ("", None, 42, "/tmp/a\x00b.wav", "/tmp/a\nb.wav", "/tmp/a\rb.wav", "/tmp/a\x7fb.wav"):
            with self.subTest(bad_local=bad_local):
                with self.assertRaises(ValueError):
                    runner.get_remote_copy_command(bad_local, "tnr-0", "/tmp/dst.wav")

        for bad_remote in (
            "",
            None,
            42,
            "relative/path.wav",
            "/",
            "/tmp/../etc/passwd",
            "/tmp/a//b.wav",
            "/tmp/a/",
            "/tmp/a\\b.wav",
            "/tmp/a\x00b.wav",
            "/tmp/a\nb.wav",
            "/tmp/a\x7fb.wav",
            "/tmp/./b.wav",
        ):
            with self.subTest(bad_remote=bad_remote):
                with self.assertRaises(ValueError):
                    runner.get_remote_copy_command("/tmp/src.wav", "tnr-0", bad_remote)

    def test_all_remote_helpers_reject_option_injection_aliases_before_subprocess(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            ref = root / "ref.wav"
            ref.write_bytes(b"audio")
            ref_sha = hashlib.sha256(b"audio").hexdigest()
            dataset = root / "dataset"
            dataset.mkdir()
            (dataset / "metadata.jsonl").write_text('{"audio_filepath":"clip.wav"}\n', encoding="utf-8")
            (dataset / "clip.wav").write_bytes(b"audio")
            zip_file = root / "voice.zip"
            zip_file.write_bytes(b"zip")

            settings = {
                "remote_root": "/remote",
                "remote_python": "/remote/python",
                "remote_model_path": "/remote/model.gguf",
            }
            tts_payload = {
                "fixtures": [
                    {"voice_type": "clone", "ref_audio": "ref.wav", "ref_audio_sha256": ref_sha}
                ]
            }
            train_fixture = {
                "sha256": "a" * 64,
                "dataset_path": "dataset",
                "audio_sha256": {"clip.wav": ref_sha},
            }
            prep_fixture = {"audio_path": "ref.wav", "audio_sha256": ref_sha}
            prof_fixture = {
                "zip_path": "voice.zip",
                "zip_sha256": hashlib.sha256(b"zip").hexdigest(),
                "model_sha256": "b" * 64,
            }
            naming_content = {"entries": [{"id": "v1", "dataset_id": "d1", "voice_profile": "calm"}]}
            naming_fixture = {**naming_content, "sha256": runner._hash_entries(naming_content)}
            export_content = {
                "chunks": [{"audio_path": "ref.wav"}],
                "audio_sha256": {"ref.wav": ref_sha},
                "per_chunk_chapters": True,
            }
            export_fixture = {**export_content, "sha256": runner._hash_entries(export_content)}
            builder_content = {"description": "calm", "samples": [], "global_seed": 1, "seeds": []}
            builder_fixture = {**builder_content, "sha256": runner._hash_entries(builder_content)}

            for bad_alias in ("-oProxyCommand=id", "-Jjump", "host:22", "user@host", "host\n", "host/sub"):
                calls = (
                    ("worker_cmd", lambda a=bad_alias: runner.get_benchmark_worker_command(["echo"], "thunder", a)),
                    ("mktemp", lambda a=bad_alias: runner.create_remote_benchmark_dataset_directory(a, "training")),
                    ("cleanup", lambda a=bad_alias: runner.apply_remote_tts_asset_cleanup(
                        a, "/tmp/alexandria-tts-benchmark-assets.abcdefghij")),
                    ("stage_tts", lambda a=bad_alias: runner._stage_remote_tts_assets(tts_payload, tmp, a)),
                    ("stage_tts_custom", lambda a=bad_alias: runner._stage_remote_tts_assets(
                        {"fixtures": [{"voice_type": "custom"}]}, tmp, a)),
                    ("tts", lambda a=bad_alias: runner._run_tts_worker(tts_payload, "thunder", settings, tmp, "/tmp/out", a)),
                    ("training", lambda a=bad_alias: runner._run_lora_training_worker(train_fixture, "thunder", settings, tmp, a)),
                    ("preparer", lambda a=bad_alias: runner._run_preparer_worker(prep_fixture, "thunder", settings, tmp, a)),
                    ("dedup", lambda a=bad_alias: runner._run_dedup_worker(train_fixture, "thunder", settings, tmp, a)),
                    ("profiling", lambda a=bad_alias: runner._run_profiling_worker(prof_fixture, "thunder", settings, tmp, a)),
                    ("naming", lambda a=bad_alias: runner._run_naming_worker(naming_fixture, "thunder", settings, tmp, a)),
                    ("export", lambda a=bad_alias: runner._run_export_worker("audacity_export", export_fixture, "thunder", settings, tmp, a)),
                    ("builder", lambda a=bad_alias: runner._run_dataset_builder_worker(builder_fixture, "thunder", settings, tmp, a, {})),
                    ("llm", lambda a=bad_alias: runner._run_llm_worker("script_generation", {}, settings, a)),
                )
                with patch.object(runner, "run_benchmark_subprocess", side_effect=AssertionError("ssh/scp ran")), \
                     patch.object(runner.subprocess, "run", side_effect=AssertionError("subprocess ran")):
                    for label, fn in calls:
                        with self.subTest(alias=bad_alias, helper=label):
                            with self.assertRaises(ValueError):
                                fn()

    def test_all_ssh_and_scp_commands_include_double_dash_and_preserve_remote_ownership(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            ref = root / "ref.wav"
            ref.write_bytes(b"audio")
            ref_sha = hashlib.sha256(b"audio").hexdigest()
            adapter = root / "adapter"
            adapter.mkdir()
            (adapter / "weights.bin").write_bytes(b"w")
            w_sha = hashlib.sha256(b"w").hexdigest()

            recorded = []

            def fake_subproc(command, **kwargs):
                recorded.append(command)
                if command[0] == "ssh" and "mktemp" in command[-1]:
                    if "tts-benchmark-assets" in command[-1]:
                        return SimpleNamespace(
                            returncode=0,
                            stdout="/tmp/alexandria-tts-benchmark-assets.abcdefghij\n",
                            stderr="",
                        )
                    if "lora-training" in command[-1]:
                        return SimpleNamespace(
                            returncode=0,
                            stdout="/tmp/alexandria-lora-training.abcdefghij\n",
                            stderr="",
                        )
                    return SimpleNamespace(
                        returncode=0,
                        stdout="/tmp/alexandria-dedup.abcdefghij\n",
                        stderr="",
                    )
                if command[0] == "ssh" and "sha256sum" in command[-1]:
                    return SimpleNamespace(returncode=0, stdout=f"{ref_sha}  /remote/model.gguf\n", stderr="")
                if command[0] == "ssh" and "_benchmark.py" in command[-1]:
                    for marker in (
                        "LORA_TRAINING_BENCHMARK_RESULT=",
                        "PREPARER_BENCHMARK_RESULT=",
                        "DEDUP_BENCHMARK_RESULT=",
                        "PROFILING_BENCHMARK_RESULT=",
                        "EXPORT_BENCHMARK_RESULT=",
                    ):
                        stage_file = marker.split("_BENCHMARK_RESULT=")[0].lower() + "_benchmark.py"
                        if stage_file in command[-1]:
                            return SimpleNamespace(returncode=0, stdout=marker + '{"status":"passed"}\n', stderr="")
                return SimpleNamespace(returncode=0, stdout="", stderr="")

            settings = {
                "remote_root": "/remote",
                "remote_python": "/remote/python",
                "remote_model_path": "/remote/model.gguf",
            }
            export_content = {
                "chunks": [{"audio_path": "ref.wav"}],
                "audio_sha256": {"ref.wav": ref_sha},
                "per_chunk_chapters": True,
            }
            export_fixture = {**export_content, "sha256": runner._hash_entries(export_content)}
            with patch.object(runner, "run_benchmark_subprocess", side_effect=fake_subproc), \
                 patch.object(runner.subprocess, "run", side_effect=fake_subproc):
                runner._stage_remote_tts_assets(
                    {
                        "fixtures": [
                            {"voice_type": "clone", "ref_audio": "ref.wav", "ref_audio_sha256": ref_sha},
                            {
                                "voice_type": "lora",
                                "adapter_path": "adapter",
                                "adapter_artifact_sha256": {"weights.bin": w_sha},
                            },
                        ]
                    },
                    tmp,
                    "tnr-0",
                )
                runner._run_lora_training_worker(
                    {"sha256": "a" * 64, "dataset_path": "dataset", "audio_sha256": {"clip.wav": ref_sha}},
                    "thunder",
                    settings,
                    tmp,
                    "tnr-0",
                )
                runner._run_preparer_worker(
                    {"audio_path": "ref.wav", "audio_sha256": ref_sha},
                    "thunder",
                    settings,
                    tmp,
                    "tnr-0",
                )
                runner._run_dedup_worker(
                    {"sha256": "a" * 64, "dataset_path": "dataset", "audio_sha256": {"clip.wav": ref_sha}},
                    "thunder",
                    settings,
                    tmp,
                    "tnr-0",
                )
                runner._run_profiling_worker(
                    {"zip_path": "ref.wav", "zip_sha256": ref_sha, "model_sha256": ref_sha},
                    "thunder",
                    settings,
                    tmp,
                    "tnr-0",
                )
                runner._run_export_worker("audacity_export", export_fixture, "thunder", settings, tmp, "tnr-0")

            self.assertGreater(len(recorded), 10)
            for cmd in recorded:
                with self.subTest(cmd=cmd):
                    self.assertIn(cmd[0], ("ssh", "scp"))
                    self.assertEqual("--", cmd[1])
                    if cmd[0] == "ssh":
                        self.assertEqual("tnr-0", cmd[2])
                    else:
                        self.assertTrue(cmd[3].startswith("tnr-0:/tmp/"))

        # Verify benchmark_execution routes ["ssh", "--", host, worker_cmd] into remote ownership
        # and benchmark_remote_execution preserves "--" across transport, probe, and cleanup.
        state = {"cancel": False, "logs": []}
        token = execution.BENCHMARK_STATE.set(state)
        try:
            cmd = runner.get_remote_benchmark_command(
                "tnr-0", ["/remote/python", "/remote/app/naming_benchmark.py", "--payload-stdin"]
            )
            with patch.object(
                remote_execution,
                "run_remote_benchmark_subprocess",
                return_value=subprocess.CompletedProcess(cmd, 0, "ok", ""),
            ) as delegated:
                res = execution.run_benchmark_subprocess(
                    cmd, capture_output=True, text=True, timeout=10
                )
            self.assertEqual("ok", res.stdout)
            delegated.assert_called_once()
            self.assertEqual(cmd, delegated.call_args.args[0])

            # Check transport/probe/cleanup commands emitted by run_remote_benchmark_subprocess.
            seen_transport = []
            seen_followups = []

            class FakeProc:
                returncode = 0

                def poll(self):
                    return 0

            def fake_start(transport_cmd, **kwargs):
                seen_transport.append(transport_cmd)
                return FakeProc()

            def fake_followup(followup_cmd, **kwargs):
                seen_followups.append(followup_cmd)
                if "get_remote_benchmark_receipt" in followup_cmd[-1]:
                    tok = shlex.split(followup_cmd[-1])[-1]
                    return subprocess.CompletedProcess(followup_cmd, 0, f"BENCHMARK_RECEIPT={tok}\n", "")
                return subprocess.CompletedProcess(followup_cmd, 0, "", "")

            with patch.object(execution, "get_benchmark_process_options", side_effect=lambda s, o: o), \
                 patch.object(remote_execution, "start_owned_subprocess", side_effect=fake_start), \
                 patch.object(remote_execution.subprocess, "run", side_effect=fake_followup):
                remote_execution.run_remote_benchmark_subprocess(
                    cmd,
                    ["/remote/python", "/remote/app/naming_benchmark.py", "--payload-stdin"],
                    state,
                    timeout=10,
                    check=False,
                    input="{}",
                    capture_output=True,
                    text=True,
                )
            self.assertEqual(1, len(seen_transport))
            self.assertEqual(["ssh", "--", "tnr-0"], seen_transport[0][:3])
            self.assertEqual(2, len(seen_followups))
            for followup in seen_followups:
                self.assertEqual(["ssh", "--", "tnr-0"], followup[:3])
        finally:
            execution.BENCHMARK_STATE.reset(token)


class BenchmarkRemotePathSafetyTests(unittest.TestCase):
    def test_get_benchmark_file_path_rejects_absolute_drive_unc_traversal_and_control(self):
        with tempfile.TemporaryDirectory() as tmp:
            proj = Path(tmp) / "proj"
            proj.mkdir()
            nested = proj / "sub"
            nested.mkdir()
            sample = proj / "sample.wav"
            sample.write_bytes(b"RIFFdata")
            (nested / "clip.wav").write_bytes(b"RIFFdata")
            (proj / "..data.wav").write_bytes(b"RIFFdata")
            (proj / "...wav").write_bytes(b"RIFFdata")

            # Valid relative paths work, including literal dot-prefixed filenames.
            for rel in ("sample.wav", "sub/clip.wav", "..data.wav", "...wav",
                        "./sample.wav", "sub/./clip.wav", "sub//clip.wav"):
                with self.subTest(valid=rel):
                    self.assertEqual(
                        os.path.realpath(str(proj / rel)),
                        validation.get_benchmark_file_path(str(proj), rel),
                    )

            # Contained absolute path works ONLY when allow_absolute=True.
            self.assertEqual(
                os.path.realpath(str(sample)),
                validation.get_benchmark_file_path(str(proj), str(sample), allow_absolute=True),
            )
            sample_digest = hashlib.sha256(sample.read_bytes()).hexdigest()
            with self.assertRaises(ValueError):
                validation.get_benchmark_verified_file_path(str(proj), str(sample), sample_digest, "sample")
            self.assertEqual(
                os.path.realpath(str(sample)),
                validation.get_benchmark_verified_file_path(
                    str(proj), str(sample), sample_digest, "sample", allow_absolute=True
                ),
            )

            # Default mode rejects contained absolute paths (F2), external absolute paths,
            # Windows drives, UNC paths, traversal (including in-root bounce), empty/dot segments,
            # NUL bytes, control chars, and non-strings.
            bad_names = (
                str(sample),
                "/etc/passwd",
                "/tmp/sample.wav",
                "C:\\sample.wav",
                "C:/sample.wav",
                "C:sample.wav",
                "c:sub/clip.wav",
                "\\\\host\\share\\sample.wav",
                "//host/share/sample.wav",
                "\\sample.wav",
                "\\\\?\\C:\\sample.wav",
                "../proj/sample.wav",
                "sub/../sample.wav",
                "..",
                ".",
                "./",
                "sample.wav\x00",
                "sample\n.wav",
                "sample\r.wav",
                "sample\x1f.wav",
                "sample\x7f.wav",
                "",
                None,
                123,
            )
            for bad in bad_names:
                with self.subTest(bad=bad):
                    with self.assertRaises(ValueError):
                        validation.get_benchmark_file_path(str(proj), bad)

    def test_get_benchmark_directory_path_rejects_absolute_and_traversal_while_allowing_dot(self):
        with tempfile.TemporaryDirectory() as tmp:
            proj = Path(tmp) / "proj"
            sub = proj / "dataset"
            sub.mkdir(parents=True)
            self.assertEqual(os.path.realpath(str(proj)), validation.get_benchmark_directory_path(str(proj), "."))
            for rel in ("dataset", "dataset/", "./dataset"):
                with self.subTest(valid=rel):
                    self.assertEqual(os.path.realpath(str(sub)), validation.get_benchmark_directory_path(str(proj), rel))
            self.assertEqual(
                os.path.realpath(str(sub)),
                validation.get_benchmark_directory_path(str(proj), str(sub), allow_absolute=True),
            )
            for bad in (
                str(sub),
                str(proj),
                "/tmp",
                "../proj/dataset",
                "dataset/..",
                "C:\\dataset",
                "C:dataset",
                "\\\\host\\share",
                "//host/share",
                "dataset//nested",
                "dataset\x00",
                "dataset\n",
                "",
                None,
            ):
                with self.subTest(bad=bad):
                    with self.assertRaises(ValueError):
                        validation.get_benchmark_directory_path(str(proj), bad)

    def test_get_remote_staging_path_blocks_escapes_and_bad_roots(self):
        root = "/tmp/alexandria-export-deadbeef"
        self.assertEqual(
            "/tmp/alexandria-export-deadbeef/nested/sample.wav",
            validation.get_remote_staging_path(root, "nested/sample.wav"),
        )
        for rel in ("./nested/sample.wav", "nested//sample.wav", "nested/./sample.wav"):
            with self.subTest(rel=rel):
                self.assertEqual(root + "/nested/sample.wav", validation.get_remote_staging_path(root, rel))
        for bad_rel in (
            "/etc/passwd",
            "/tmp/alexandria-export-deadbeef/sample.wav",
            "../outside.wav",
            "sub/../sample.wav",
            "..",
            ".",
            "./",
            "C:\\sample.wav",
            "C:sample.wav",
            "\\\\host\\share\\a.wav",
            "//host/share/a.wav",
            "nested\\sample.wav",
            "sample.wav\x00",
            "sample\n.wav",
            "sample\x7f.wav",
            "",
            None,
        ):
            with self.subTest(bad_rel=bad_rel):
                with self.assertRaises(ValueError):
                    validation.get_remote_staging_path(root, bad_rel)
                with self.assertRaises(ValueError):
                    validation.validate_benchmark_relative_path(bad_rel, allow_backslash=False)

        with self.assertRaises(ValueError):
            validation.get_benchmark_artifact_name("a\x7fb")
        with self.assertRaises(ValueError):
            validation.get_benchmark_artifact_name("a\x1fb")
        with self.assertRaises(ValueError):
            validation.validate_benchmark_relative_path("a\x1fb")
        with self.assertRaises(ValueError):
            validation.validate_benchmark_relative_path(r"sub\..\outside", allow_backslash=True)

        for bad_root in (
            "",
            None,
            "/",
            "relative/root",
            "/tmp/../etc",
            "/tmp/a//b",
            "/tmp/a/",
            "/tmp/a\\b",
            "/tmp/a\x00b",
            "/tmp/a\nb",
            "/tmp/./a",
        ):
            with self.subTest(bad_root=bad_root):
                with self.assertRaises(ValueError):
                    validation.get_remote_staging_path(bad_root, "sample.wav")

    def test_export_and_remote_workers_reject_absolute_escaping_and_poisoned_paths_before_ssh(self):
        with tempfile.TemporaryDirectory() as tmp:
            proj = Path(tmp) / "proj"
            proj.mkdir()
            sample = proj / "sample.wav"
            sample.write_bytes(b"RIFFdata")
            digest = hashlib.sha256(b"RIFFdata").hexdigest()
            settings = {
                "remote_root": "/remote",
                "remote_python": "/remote/python",
                "remote_model_path": "/remote/model.gguf",
            }

            # 1. Exact F2 exploit: contained absolute path key in export fixture.
            for bad_key in (str(sample), "../proj/sample.wav", "/etc/passwd", "C:sample.wav", "a\\b.wav", "a\x00b.wav"):
                content = {
                    "chunks": [{"audio_path": bad_key}],
                    "audio_sha256": {bad_key: digest},
                    "per_chunk_chapters": True,
                }
                fixture = {**content, "id": "exp-1", "sha256": runner._hash_entries(content)}
                with self.subTest(stage="validate_export", key=bad_key):
                    with self.assertRaises(ValueError):
                        runner._validate_export_fixture(fixture, str(proj))
                # Even if _validate_export_fixture is bypassed, _run_export_worker must refuse before ssh/scp.
                with self.subTest(stage="run_export_bypass", key=bad_key), \
                     patch.object(runner, "_validate_export_fixture"), \
                     patch.object(runner, "run_benchmark_subprocess", side_effect=AssertionError("ssh/scp ran")):
                    with self.assertRaises(ValueError):
                        runner._run_export_worker("audacity_export", fixture, "thunder", settings, str(proj), "tnr-0")

            # 2. Direct _run_lora_training_worker and _run_dedup_worker reject bad relative_path before mktemp/scp.
            for bad_key in ("/etc/cron.d/pwn", "../../escape.wav", "C:clip.wav", "sub\\clip.wav", "clip\x00.wav"):
                bad_fixture = {"sha256": "a" * 64, "dataset_path": "dataset", "audio_sha256": {bad_key: digest}}
                with patch.object(runner, "run_benchmark_subprocess", side_effect=AssertionError("ssh/scp ran")):
                    with self.subTest(stage="training", key=bad_key), self.assertRaises(ValueError):
                        runner._run_lora_training_worker(bad_fixture, "thunder", settings, str(proj), "tnr-0")
                    with self.subTest(stage="dedup", key=bad_key), self.assertRaises(ValueError):
                        runner._run_dedup_worker(bad_fixture, "thunder", settings, str(proj), "tnr-0")

            # 3. Poisoned or shell-metacharacter digest tokens cannot escape /tmp or inject commands.
            for bad_digest in (
                "../etc", "a/b", "a\\b", "a:b", "a\x00b", "a\nb", "..",
                "$(id)", "`id`", "a;id", "a b", "'quoted'", "-flag", ".hidden", "a" * 129,
            ):
                with patch.object(runner, "_validate_export_fixture"), \
                     patch.object(runner, "run_benchmark_subprocess", side_effect=AssertionError("ssh/scp ran")):
                    with self.subTest(stage="export_digest", digest=bad_digest), self.assertRaises(ValueError):
                        runner._run_export_worker(
                            "audacity_export",
                            {"sha256": bad_digest, "chunks": [], "audio_sha256": {"sample.wav": digest}, "per_chunk_chapters": True},
                            "thunder",
                            settings,
                            str(proj),
                            "tnr-0",
                        )
                    with self.subTest(stage="preparer_digest", digest=bad_digest), self.assertRaises(ValueError):
                        runner._run_preparer_worker(
                            {"audio_path": "sample.wav", "audio_sha256": bad_digest},
                            "thunder",
                            settings,
                            str(proj),
                            "tnr-0",
                        )
                    with self.subTest(stage="profiling_digest", digest=bad_digest), self.assertRaises(ValueError):
                        runner._run_profiling_worker(
                            {"zip_path": "sample.wav", "zip_sha256": bad_digest, "model_sha256": digest},
                            "thunder",
                            settings,
                            str(proj),
                            "tnr-0",
                        )
                    with self.subTest(stage="tts_digest", digest=bad_digest), self.assertRaises(ValueError):
                        runner._stage_remote_tts_assets(
                            {"fixtures": [{"voice_type": "clone", "ref_audio": "sample.wav", "ref_audio_sha256": bad_digest}]},
                            str(proj),
                            "tnr-0",
                        )

            # 4. Control characters, traversal, or backslashes in remote settings are refused before ssh/scp.
            for bad_setting in (
                "/remote\nroot",
                "/remote\x00root",
                "/remote\rroot",
                "/remote/../etc",
                "/remote\\root",
            ):
                with patch.object(runner, "run_benchmark_subprocess", side_effect=AssertionError("ssh/scp ran")):
                    with self.subTest(bad_setting=bad_setting), self.assertRaises(ValueError):
                        runner._run_llm_worker(
                            "script_generation",
                            {},
                            {"remote_root": bad_setting, "remote_python": "/remote/python"},
                            "tnr-0",
                        )
                    with self.subTest(bad_python=bad_setting), self.assertRaises(ValueError):
                        runner._run_llm_worker(
                            "script_generation",
                            {},
                            {"remote_root": "/remote", "remote_python": bad_setting},
                            "tnr-0",
                        )
                    with self.subTest(bad_tts_root=bad_setting), self.assertRaises(ValueError):
                        runner._run_tts_worker(
                            {"fixtures": [{"voice_type": "clone", "ref_audio": "sample.wav", "ref_audio_sha256": digest}]},
                            "thunder",
                            {"remote_root": bad_setting, "remote_python": "/remote/python"},
                            str(proj),
                            "/tmp/out",
                            "tnr-0",
                        )
                    with self.subTest(bad_tts_out=bad_setting), self.assertRaises(ValueError):
                        runner._run_tts_worker(
                            {"fixtures": [{"voice_type": "clone", "ref_audio": "sample.wav", "ref_audio_sha256": digest}]},
                            "thunder",
                            {"remote_root": "/remote", "remote_python": "/remote/python"},
                            str(proj),
                            bad_setting,
                            "tnr-0",
                        )
                    for key in ("remote_root", "remote_python"):
                        with self.subTest(export_setting=key, bad=bad_setting), \
                             patch.object(runner, "_validate_export_fixture"), self.assertRaises(ValueError):
                            runner._run_export_worker(
                                "audacity_export",
                                {"sha256": "a" * 64, "chunks": [], "audio_sha256": {"sample.wav": digest}},
                                "thunder", {**settings, key: bad_setting}, str(proj), "tnr-0")
                    with self.subTest(bad_model_path=bad_setting), self.assertRaises(ValueError):
                        runner._run_profiling_worker(
                            {"zip_path": "sample.wav", "zip_sha256": digest, "model_sha256": digest},
                            "thunder",
                            {"remote_root": "/remote", "remote_python": "/remote/python", "remote_model_path": bad_setting},
                            str(proj),
                            "tnr-0",
                        )

            # 4b. Flag-shaped remote_output_dir cannot cause argparse confusion on the remote TTS worker.
            for bad_out in ("--asset-root", "-o"):
                with patch.object(runner, "run_benchmark_subprocess", side_effect=AssertionError("ssh/scp ran")):
                    with self.subTest(bad_out=bad_out), self.assertRaises(ValueError):
                        runner._run_tts_worker(
                            {"fixtures": [{"voice_type": "custom"}]},
                            "thunder",
                            {"remote_root": "/remote", "remote_python": "/remote/python"},
                            str(proj),
                            bad_out,
                            "tnr-0",
                        )

            # 4c. Direct worker calls reject unsafe dataset_path, audio_path, and zip_path before ssh/scp.
            for bad_rel in ("/etc", "../outside", "C:ds", "ds\x00"):
                with patch.object(runner, "run_benchmark_subprocess", side_effect=AssertionError("ssh/scp ran")):
                    with self.subTest(stage="train_ds", bad_rel=bad_rel), self.assertRaises(ValueError):
                        runner._run_lora_training_worker(
                            {"sha256": "a" * 64, "dataset_path": bad_rel, "audio_sha256": {}},
                            "thunder", settings, str(proj), "tnr-0",
                        )
                    with self.subTest(stage="dedup_ds", bad_rel=bad_rel), self.assertRaises(ValueError):
                        runner._run_dedup_worker(
                            {"sha256": "a" * 64, "dataset_path": bad_rel, "audio_sha256": {}},
                            "thunder", settings, str(proj), "tnr-0",
                        )
                    with self.subTest(stage="prep_audio", bad_rel=bad_rel), self.assertRaises(ValueError):
                        runner._run_preparer_worker(
                            {"audio_path": bad_rel, "audio_sha256": digest},
                            "thunder", settings, str(proj), "tnr-0",
                        )
                    with self.subTest(stage="prof_zip", bad_rel=bad_rel), self.assertRaises(ValueError):
                        runner._run_profiling_worker(
                            {"zip_path": bad_rel, "zip_sha256": digest, "model_sha256": digest},
                            "thunder", settings, str(proj), "tnr-0",
                        )

            # 4d. tts_benchmark.execute_payload rejects contained absolute LoRA adapter_path without asset_root.
            import contextlib
            import sys as _sys
            import tts_benchmark as tts_worker
            adapter = proj / "adapter"
            adapter.mkdir()
            (adapter / "training_meta.json").write_text("{}", encoding="utf-8")
            lora_payload = {
                "fixtures": [{
                    "id": "lora-1", "voice_type": "lora", "text": "Hello", "seed": 1,
                    "adapter_path": str(adapter), "adapter_artifact_sha256": {},
                }],
                "repetitions": 1,
            }
            @contextlib.contextmanager
            def _snap(p):
                yield p, "gen"
            with patch.object(tts_worker, "__file__", str(proj / "app" / "tts_benchmark.py")), \
                 patch.object(tts_worker, "TTSEngine"), \
                 patch.object(tts_worker, "ensure_adapter_generation_snapshot", side_effect=_snap) as snap_mock, \
                 patch.dict(_sys.modules, torch=SimpleNamespace(manual_seed=lambda seed: None)):
                res = tts_worker.execute_payload(lora_payload, str(proj / "out-lora"))
                self.assertEqual("failed", res[0]["status"])
                snap_mock.assert_not_called()
                # The runner stages an adapter at an absolute path under the asset root: that must load.
                tts_worker.execute_payload(lora_payload, str(proj / "out-lora"), asset_root=str(proj))
                snap_mock.assert_called_once_with(os.path.realpath(str(adapter)))
                # An absolute clone reference is only for staged assets too.
                clone_payload = {"repetitions": 1, "fixtures": [{
                    "id": "clone-1", "voice_type": "clone", "text": "Hello", "seed": 1, "speaker": "C",
                    "ref_text": "x", "ref_audio": str(sample), "ref_audio_sha256": digest}]}
                res = tts_worker.execute_payload(clone_payload, str(proj / "out-clone"))
                self.assertIn("outside the project", res[0]["error"])

            # 5. Export refuses a second bad key before transferring the first valid key.
            with patch.object(runner, "_validate_export_fixture"), \
                 patch.object(runner, "run_benchmark_subprocess", side_effect=AssertionError("ssh/scp ran")):
                with self.assertRaises(ValueError):
                    runner._run_export_worker(
                        "audacity_export",
                        {
                            "sha256": "a" * 64,
                            "chunks": [],
                            "audio_sha256": {"sample.wav": digest, "/etc/passwd": digest},
                            "per_chunk_chapters": True,
                        },
                        "thunder",
                        settings,
                        str(proj),
                        "tnr-0",
                    )

    def test_training_dataset_spellings_that_the_app_trains_still_benchmark(self):
        """"./" names, "//" names, "dataset/" and a contained absolute folder worked before #4141."""
        import benchmark_fixtures as fixtures
        for audio, dataset_arg in (("wavs/clip{}.wav", "dataset/"), ("./wavs/clip{}.wav", "./dataset"),
                                   ("wavs//clip{}.wav", None)):
            with self.subTest(audio=audio, dataset=dataset_arg), tempfile.TemporaryDirectory() as tmp:
                root = Path(os.path.realpath(tmp))
                wavs = root / "dataset" / "wavs"
                wavs.mkdir(parents=True)
                rows = []
                for index in range(4):
                    (wavs / f"clip{index}.wav").write_bytes(b"RIFF%d" % index)
                    rows.append(json.dumps({"audio_filepath": audio.format(index), "text": f"Line {index}."}))
                (root / "dataset" / "metadata.jsonl").write_text("\n".join(rows) + "\n", encoding="utf-8")
                fixture = fixtures.build_lora_training_manifest(
                    [{"dataset_path": dataset_arg or str(root / "dataset"), "sample_count": 4}], str(root))["fixtures"][0]
                self.assertEqual("dataset", fixture["dataset_path"])
                runner._validate_lora_training_fixture(fixture, str(root))
                self.assertFalse([key for key in fixture["audio_sha256"] if "\\" in key])
                copied = []

                def transport(command, copied=copied, **kwargs):
                    if command[0] == "scp":
                        copied.append(command[-1].split(":", 1)[1])
                    return SimpleNamespace(returncode=0, stdout="/tmp/alexandria-lora-training.abcdefghij\n", stderr="")

                with patch.object(runner, "run_benchmark_subprocess", side_effect=transport), \
                     patch.object(runner.subprocess, "run", side_effect=transport), \
                     patch.object(runner, "run_benchmark_worker", return_value={"status": "passed"}):
                    runner._run_lora_training_worker(
                        fixture, "thunder", {"remote_root": "/remote", "remote_python": "/remote/python"}, str(root), "tnr-0")
                staged = "/tmp/alexandria-lora-training.abcdefghij/"
                self.assertEqual({staged + "metadata.jsonl", *(f"{staged}wavs/clip{i}.wav" for i in range(4))}, set(copied))

        # Windows-built training manifest normalizes reference_relative separators to "/" for remote staging.
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(os.path.realpath(tmp))
            wavs = root / "dataset" / "wavs"
            wavs.mkdir(parents=True)
            (wavs / "clip0.wav").write_bytes(b"RIFF0")
            (root / "dataset" / "metadata.jsonl").write_text(
                json.dumps({"audio_filepath": "wavs/clip0.wav", "text": "Line 0."}) + "\n",
                encoding="utf-8",
            )
            real_relpath = os.path.relpath

            def win_relpath(path, start=os.curdir):
                return real_relpath(path, start).replace("/", "\\")

            win_os = SimpleNamespace(
                sep="\\",
                path=SimpleNamespace(
                    abspath=os.path.abspath,
                    realpath=os.path.realpath,
                    splitext=os.path.splitext,
                    basename=os.path.basename,
                    relpath=win_relpath,
                ),
            )
            with patch.object(fixtures, "os", win_os):
                fixture = fixtures.build_lora_training_manifest(
                    [{"dataset_path": "dataset", "sample_count": 1}], str(root)
                )["fixtures"][0]
            self.assertEqual("wavs/clip0.wav", fixture["reference_audio"])
            self.assertEqual(["wavs/clip0.wav"], list(fixture["audio_sha256"]))
            self.assertFalse([key for key in fixture["audio_sha256"] if "\\" in key])

        # Contained absolute paths given to non-export builders normalize to relative paths.
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(os.path.realpath(tmp))
            ref = root / "sub" / "ref.wav"
            ref.parent.mkdir()
            ref.write_bytes(b"RIFF")
            adapter = root / "adapters" / "voice1"
            adapter.mkdir(parents=True)
            for name in ("adapter_config.json", "adapter_model.safetensors", "ref_sample.wav", "training_meta.json"):
                (adapter / name).write_bytes(b"{}")
            dedup_ds = root / "dedup_ds"
            dedup_ds.mkdir()
            rows = []
            for i in range(2):
                (dedup_ds / f"c{i}.wav").write_bytes(b"RIFF%d" % i)
                rows.append(json.dumps({"audio_filepath": f"c{i}.wav", "text": f"L{i}"}))
            (dedup_ds / "metadata.jsonl").write_text("\n".join(rows) + "\n", encoding="utf-8")
            z = root / "voice.zip"
            z.write_bytes(b"PK")
            m = root / "model.gguf"
            m.write_bytes(b"GGUF")

            self.assertEqual(
                "sub/ref.wav",
                fixtures.build_tts_clone_manifest(
                    [{"ref_audio": str(ref), "text": "Hi", "ref_text": "Ref"}], str(root)
                )["fixtures"][0]["ref_audio"].replace("\\", "/"),
            )
            self.assertEqual(
                "adapters/voice1",
                fixtures.build_tts_lora_manifest(
                    [{"adapter_path": str(adapter), "text": "Hi"}], str(root)
                )["fixtures"][0]["adapter_path"].replace("\\", "/"),
            )
            self.assertEqual(
                "sub/ref.wav",
                fixtures.build_voicelab_preparer_manifest(
                    [{"audio_path": str(ref)}], str(root)
                )["fixtures"][0]["audio_path"].replace("\\", "/"),
            )
            self.assertEqual(
                "dedup_ds",
                fixtures.build_voicelab_dedup_manifest(
                    [{"dataset_path": str(dedup_ds), "samples_per_volume": 1}], str(root)
                )["fixtures"][0]["dataset_path"].replace("\\", "/"),
            )
            prof = fixtures.build_voicelab_profiling_manifest(
                [{"zip_path": str(z), "model_path": str(m)}], str(root)
            )["fixtures"][0]
            self.assertEqual(("voice.zip", "model.gguf"), (prof["zip_path"], prof["model_path"]))

    def test_valid_thunder_remote_staging_and_command_parity(self):
        """Valid Thunder remote export/clone commands preserve exact payloads and remote targets."""
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            nested = root / "nested"
            nested.mkdir()
            wav = nested / "clip.wav"
            wav.write_bytes(b"RIFFdata")
            digest = hashlib.sha256(b"RIFFdata").hexdigest()
            export_content = {
                "chunks": [{"audio_path": "nested/clip.wav"}],
                "audio_sha256": {"nested/clip.wav": digest},
                "per_chunk_chapters": True,
            }
            export_sha = runner._hash_entries(export_content)
            export_fixture = {**export_content, "id": "exp-1", "sha256": export_sha}
            settings = {"remote_root": "/srv/aa2", "remote_python": "/srv/venv/bin/python"}
            calls = []

            def fake_subproc(command, **kwargs):
                calls.append((command, kwargs.get("input")))
                if command[0] == "ssh" and "export_benchmark.py" in command[-1]:
                    return SimpleNamespace(
                        returncode=0, stdout='EXPORT_BENCHMARK_RESULT={"status":"passed"}\n', stderr=""
                    )
                return SimpleNamespace(returncode=0, stdout="", stderr="")

            with patch.object(runner, "run_benchmark_subprocess", side_effect=fake_subproc):
                result = runner._run_export_worker(
                    "audacity_export", export_fixture, "thunder", settings, str(root), "tnr-0"
                )
            self.assertEqual({"status": "passed"}, result)
            self.assertEqual(3, len(calls))
            expected_root = f"/tmp/alexandria-export-{export_sha}"
            self.assertEqual(
                ["ssh", "--", "tnr-0", shlex.join(["mkdir", "-p", "--", f"{expected_root}/nested"])],
                calls[0][0],
            )
            self.assertEqual(
                [
                    "scp",
                    "--",
                    os.path.join(str(root), "nested/clip.wav"),
                    f"tnr-0:{expected_root}/nested/clip.wav",
                ],
                calls[1][0],
            )
            self.assertEqual(
                [
                    "ssh",
                    "--",
                    "tnr-0",
                    shlex.join(["/srv/venv/bin/python", "/srv/aa2/app/export_benchmark.py", "--payload-stdin"]),
                ],
                calls[2][0],
            )
            self.assertIn(f'"source_root": "{expected_root}"', calls[2][1])


class BenchmarkSshAndPathPropertyTests(unittest.TestCase):
    @given(
        bad_alias=st.one_of(
            st.text(max_size=32).map(lambda s: "-" + s),
            st.tuples(st.text(max_size=12), st.sampled_from([" ", "\t", "\n", "\r", "\x00", ":", "/", "\\", "@", ";"]), st.text(max_size=12)).map(
                lambda parts: "".join(parts)
            ),
        )
    )
    @example(bad_alias="-oProxyCommand=id")
    @example(bad_alias="-Jjump")
    @example(bad_alias="tnr-0\n")
    @example(bad_alias="user@host")
    @example(bad_alias="host:22")
    @example(bad_alias="host/path")
    @example(bad_alias="host\x00")
    def test_any_option_or_metachar_ssh_alias_is_rejected(self, bad_alias):
        with self.assertRaises(ValueError):
            validation.validate_benchmark_ssh_alias(bad_alias)
        with self.assertRaises(ValueError):
            runner.get_remote_benchmark_command(bad_alias, ["echo", "ok"])
        with self.assertRaises(ValueError):
            runner.get_remote_copy_command("/tmp/src.wav", bad_alias, "/tmp/dst.wav")

    @given(
        alias=st.from_regex(r"\A[A-Za-z0-9][A-Za-z0-9._-]{0,40}\Z", fullmatch=True),
        args=st.lists(
            st.text(
                alphabet=st.characters(blacklist_categories=("Cs",), blacklist_characters="\x00"),
                min_size=1,
                max_size=24,
            ),
            min_size=1,
            max_size=5,
        ),
    )
    @example(alias="tnr-0", args=["echo", "ok"])
    def test_valid_ssh_alias_roundtrips_arguments_after_double_dash(self, alias, args):
        cmd = runner.get_remote_benchmark_command(alias, args)
        self.assertEqual(["ssh", "--", alias], cmd[:3])
        self.assertEqual(4, len(cmd))
        self.assertEqual(args, shlex.split(cmd[3]))

    @given(
        bad_rel=st.one_of(
            st.text(alphabet=st.characters(blacklist_categories=("Cs",)), max_size=24).map(lambda s: "/" + s),
            st.text(alphabet=st.characters(blacklist_categories=("Cs",)), max_size=24).map(lambda s: "\\" + s),
            st.tuples(st.sampled_from("ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz"), st.text(alphabet=st.characters(blacklist_categories=("Cs",)), max_size=20)).map(
                lambda pair: f"{pair[0]}:{pair[1]}"
            ),
            st.text(alphabet=st.characters(whitelist_categories=("Ll", "Nd"), whitelist_characters="_-"), max_size=12).map(
                lambda s: f"{s}/../escape.wav" if s else "../escape.wav"
            ),
            st.tuples(
                st.text(alphabet=st.characters(whitelist_categories=("Ll", "Nd")), max_size=10),
                st.sampled_from(["\x00", "\n", "\r", "\\"]),
                st.text(alphabet=st.characters(whitelist_categories=("Ll", "Nd")), max_size=10),
            ).map(lambda parts: "".join(parts)),
        )
    )
    @example(bad_rel="/etc/passwd")
    @example(bad_rel="/tmp/alexandria-export-deadbeef/sample.wav")
    @example(bad_rel="../escape.wav")
    @example(bad_rel="C:sample.wav")
    @example(bad_rel="C:\\sample.wav")
    @example(bad_rel="\\\\host\\share\\sample.wav")
    @example(bad_rel="sample\x00.wav")
    def test_any_absolute_drive_traversal_backslash_or_control_remote_path_is_rejected(self, bad_rel):
        with self.assertRaises(ValueError):
            validation.get_remote_staging_path("/tmp/alexandria-export-deadbeef", bad_rel)

    @given(
        segments=st.lists(
            st.text(
                alphabet=st.characters(
                    whitelist_categories=("Ll", "Lu", "Nd"),
                    whitelist_characters="-_.",
                ),
                min_size=1,
                max_size=16,
            ).filter(lambda s: s not in (".", "..")),
            min_size=1,
            max_size=4,
        ),
        joiner=st.sampled_from(["/", "//", "/./"]),
        lead=st.sampled_from(["", "./"]),
    )
    @example(segments=["nested", "sample.wav"], joiner="/", lead="")
    @example(segments=["..data.wav"], joiner="/", lead="")
    @example(segments=["wavs", "clip0.wav"], joiner="//", lead="./")
    def test_valid_relative_remote_staging_paths_always_stay_strictly_inside_root(self, segments, joiner, lead):
        root = "/tmp/alexandria-export-deadbeef"
        rel = "/".join(segments)
        remote_path = validation.get_remote_staging_path(root, lead + joiner.join(segments))
        self.assertTrue(remote_path.startswith(root + "/"))
        self.assertEqual(posixpath.normpath(remote_path), remote_path)
        self.assertEqual(posixpath.join(root, rel), remote_path)

    @given(
        stem=st.text(
            alphabet=st.characters(whitelist_categories=("Ll", "Lu", "Nd"), whitelist_characters="-_"),
            min_size=1,
            max_size=16,
        )
    )
    @example(stem="sample")
    def test_get_benchmark_file_path_rejects_contained_absolute_path_and_accepts_relative(self, stem):
        with tempfile.TemporaryDirectory() as tmp:
            target = Path(tmp) / f"{stem}.wav"
            target.write_bytes(b"RIFF")
            self.assertEqual(
                os.path.realpath(str(target)),
                validation.get_benchmark_file_path(tmp, f"{stem}.wav"),
            )
            with self.assertRaises(ValueError):
                validation.get_benchmark_file_path(tmp, str(target))


if __name__ == "__main__":
    unittest.main()
