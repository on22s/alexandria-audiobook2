"""Tests for Transformers 5.x compatibility, qwen-tts shims, and pinned model revisions."""
import ast
import json
import os
from pathlib import Path
import re
import shlex
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from packaging.requirements import Requirement

import model_revisions
import qwen_tts_compat
from source_sweep import app_python_files
import synthesis_recovery_native as srn
from synthesis_recovery_identity import RecoveryIdentityUnavailable
import train_lora
import tts

APP = Path(__file__).resolve().parent.parent
ROOT = APP.parent


def _parse_reqs_for_python(path, python_ver, **system):
    lines = [line.partition(" #")[0].strip() for line in path.read_text(encoding="utf-8").splitlines()]
    reqs = [Requirement(line) for line in lines if line and not line.startswith(("#", "-"))]
    env = {
        "python_version": python_ver,
        "python_full_version": f"{python_ver}.0",
        "sys_platform": "linux",
        "platform_system": "Linux",
        "platform_machine": "x86_64",
        "os_name": "posix",
        **system,
    }
    return {re.sub(r"[-_.]+", "-", r.name).lower(): str(r.specifier)
            for r in reqs if not r.marker or r.marker.evaluate(env)}


class ModelRevisionsTests(unittest.TestCase):
    EXPECTED_REPOS = (
        "Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice",
        "Qwen/Qwen3-TTS-12Hz-1.7B-Base",
        "Qwen/Qwen3-TTS-12Hz-1.7B-VoiceDesign",
        "Qwen/Qwen3-ForcedAligner-0.6B",
        "speechbrain/spkrec-ecapa-voxceleb",
        "facebook/wav2vec2-large-960h",
        "openai/whisper-base",
        "pyannote/speaker-diarization-community-1",
    )

    def test_single_source_revisions_cover_every_app_model_with_40_hex_shas(self):
        revisions = model_revisions.get_model_revisions()
        for repo_id in self.EXPECTED_REPOS:
            with self.subTest(repo_id=repo_id):
                rev = model_revisions.get_model_revision(repo_id)
                self.assertEqual(revisions[repo_id], rev)
                self.assertRegex(rev, r"^[0-9a-f]{40}$")
        self.assertIsNone(model_revisions.get_model_revision("unknown/unpinned-model"))
        self.assertIsNone(model_revisions.get_model_revision(""))

    def test_tts_cache_lookup_and_download_use_fixed_revision(self):
        repo_id = "Qwen/Qwen3-TTS-12Hz-1.7B-Base"
        expected_rev = model_revisions.get_model_revision(repo_id)
        seen_cache_calls = []

        def fake_cache(model_id, filename, **kwargs):
            seen_cache_calls.append((model_id, filename, kwargs))
            return "/cached/snapshots/abc/config.json"

        with patch("huggingface_hub.try_to_load_from_cache", side_effect=fake_cache):
            self.assertEqual("/cached/snapshots/abc", tts.TTSEngine._resolve_local_model_path(repo_id))
            self.assertEqual("/cached/snapshots/abc", tts.TTSEngine._resolve_local_model_path("unpinned/model"))

        self.assertEqual((repo_id, "config.json", {"revision": expected_rev}), seen_cache_calls[0])
        self.assertEqual(("unpinned/model", "config.json", {}), seen_cache_calls[1])

        loaded_from = []
        fake_cls = SimpleNamespace(from_pretrained=lambda src, **kw: loaded_from.append((src, kw)) or SimpleNamespace())
        with (patch.object(tts.TTSEngine, "_resolve_local_model_path", return_value=None),
              patch("huggingface_hub.snapshot_download", return_value="/snap/pinned") as snap_dl):
            tts.TTSEngine._load_model_attempt(fake_cls, repo_id, {"dtype": "fp32"})
        snap_dl.assert_called_once_with(repo_id=repo_id, revision=expected_rev)
        self.assertEqual([("/snap/pinned", {"dtype": "fp32"})], loaded_from)

    def test_a_damaged_download_is_completed_at_the_fixed_revision(self):
        repo_id = "Qwen/Qwen3-TTS-12Hz-1.7B-Base"
        loaded_from = []

        def load(source, **_kwargs):
            loaded_from.append(source)
            if source == "/snap/damaged":
                raise OSError("a file is missing")
            return SimpleNamespace()

        with (patch.object(tts.TTSEngine, "_resolve_local_model_path", return_value="/snap/damaged"),
              patch("huggingface_hub.snapshot_download", return_value="/snap/pinned") as snap_dl):
            tts.TTSEngine._load_model_attempt(SimpleNamespace(from_pretrained=load), repo_id, {"dtype": "fp32"})
        snap_dl.assert_called_once_with(repo_id=repo_id, revision=model_revisions.get_model_revision(repo_id))
        self.assertEqual(["/snap/damaged", "/snap/pinned"], loaded_from)

    def test_a_download_from_before_the_fixed_revision_is_used_offline(self):
        repo_id = "Qwen/Qwen3-TTS-12Hz-1.7B-Base"

        def cached(_model_id, _name, revision=None):
            return None if revision else "/snap/older/config.json"

        with patch("huggingface_hub.try_to_load_from_cache", side_effect=cached):
            self.assertEqual("/snap/older", tts.TTSEngine._resolve_local_model_path(repo_id))

        def download(repo_id, allow_patterns, revision=None, local_files_only=False):
            if revision or not local_files_only:
                raise OSError("offline")
            return "/snap/older"

        with patch("huggingface_hub.snapshot_download", side_effect=download):
            self.assertEqual(Path("/snap/older"), train_lora.resolve_training_base(repo_id))

    def test_a_failed_training_download_keeps_its_own_error(self):
        from huggingface_hub.errors import LocalEntryNotFoundError

        repo_id = "Qwen/Qwen3-TTS-12Hz-1.7B-Base"
        stopped = f"/cache/snapshots/{model_revisions.get_model_revision(repo_id)}"
        for cached in (LocalEntryNotFoundError("not in the cache"), stopped):
            with (self.subTest(cached=cached),
                  patch("huggingface_hub.snapshot_download", side_effect=[OSError("no space left on device"), cached]),
                  self.assertRaisesRegex(OSError, "no space left on device")):
                train_lora.resolve_training_base(repo_id)

    def test_a_download_is_also_found_as_main(self):
        """An app version without fixed revisions, and mlx-audio, look for `main` when offline."""
        from huggingface_hub import try_to_load_from_cache

        repo_id = "Qwen/Qwen3-TTS-12Hz-1.7B-Base"
        revision = model_revisions.get_model_revision(repo_id)
        with tempfile.TemporaryDirectory() as tmp:
            repo = Path(tmp) / "models--Qwen--Qwen3-TTS-12Hz-1.7B-Base"
            folder = repo / "snapshots" / revision
            folder.mkdir(parents=True)
            (folder / "config.json").write_text("{}", encoding="utf-8")
            with patch("huggingface_hub.snapshot_download", return_value=str(folder)):
                self.assertEqual(str(folder), model_revisions.download_model_snapshot(repo_id))
                self.assertEqual(str(folder / "config.json"), try_to_load_from_cache(repo_id, "config.json", cache_dir=tmp))
                (repo / "refs" / "main").write_text("0" * 40, encoding="utf-8")
                model_revisions.download_model_snapshot(repo_id)
            self.assertEqual("0" * 40, (repo / "refs" / "main").read_text(encoding="utf-8"))

    def test_every_download_of_a_voice_model_is_also_found_as_main(self):
        repo_id = "Qwen/Qwen3-TTS-12Hz-1.7B-Base"
        revision = model_revisions.get_model_revision(repo_id)

        def load(folder, **_options):
            if folder == "/damaged":
                raise OSError("a file is missing")
            return folder

        def load_voice(cached):
            with patch.object(tts.TTSEngine, "_resolve_local_model_path", return_value=cached):
                return tts.TTSEngine._load_model(SimpleNamespace(from_pretrained=load), repo_id, {})

        for name, download in {"first voice": lambda: load_voice(None), "repair": lambda: load_voice("/damaged"),
                               "training": lambda: train_lora.resolve_training_base(repo_id)}.items():
            with self.subTest(name), tempfile.TemporaryDirectory() as tmp:
                folder = Path(tmp) / "repo" / "snapshots" / revision
                folder.mkdir(parents=True)
                with patch("huggingface_hub.snapshot_download", return_value=str(folder)):
                    self.assertEqual(str(folder), str(download()))
                self.assertEqual(revision, (Path(tmp) / "repo" / "refs" / "main").read_text(encoding="utf-8"))

    def test_a_name_that_cannot_be_written_does_not_stop_the_download(self):
        repo_id = "Qwen/Qwen3-TTS-12Hz-1.7B-Base"

        def write_half(path, text, **_options):
            path.touch()
            raise OSError("no space left on device")

        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp) / "snapshots" / model_revisions.get_model_revision(repo_id)
            folder.mkdir(parents=True)
            with (patch("huggingface_hub.snapshot_download", return_value=str(folder)),
                  patch.object(Path, "write_text", write_half)):
                self.assertEqual(str(folder), model_revisions.download_model_snapshot(repo_id))
            self.assertEqual([], list((Path(tmp) / "refs").iterdir()))

    def test_speaker_models_load_a_fixed_revision(self):
        found = 0
        for path in (ROOT / "alexandria_preparer_rocm_compatible.py", *sorted(ROOT.glob("zanoba_preparer_*.py")),
                     *app_python_files(ROOT / "tools"),
                     *sorted((APP / "experiments").glob("*.py"))):
            for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
                wanted = {"Pipeline.from_pretrained": "revision", "EncoderClassifier.from_hparams": "fetch_config"}.get(
                    ast.unparse(node.func) if isinstance(node, ast.Call) else None)
                if wanted:
                    found += 1
                    with self.subTest(file=path.name, line=node.lineno):
                        self.assertIn(wanted, [keyword.arg for keyword in node.keywords])
        self.assertGreaterEqual(found, 4)

    def test_train_lora_resolve_training_base_passes_fixed_revision(self):
        repo_id = "Qwen/Qwen3-TTS-12Hz-1.7B-Base"
        expected_rev = model_revisions.get_model_revision(repo_id)
        with patch("huggingface_hub.snapshot_download", return_value="/snap/base") as snap_dl:
            folder = train_lora.resolve_training_base(repo_id)
        self.assertEqual(Path("/snap/base"), folder)
        _, kwargs = snap_dl.call_args
        self.assertEqual(repo_id, kwargs["repo_id"])
        self.assertEqual(expected_rev, kwargs["revision"])

    def test_offline_cache_lookup_finds_existing_snapshot_at_pinned_revision(self):
        from huggingface_hub import try_to_load_from_cache

        sha = model_revisions.get_model_revision("Qwen/Qwen3-TTS-12Hz-1.7B-Base")
        with tempfile.TemporaryDirectory() as tmp:
            cache_dir = Path(tmp)
            snap = cache_dir / "models--Qwen--Qwen3-TTS-12Hz-1.7B-Base" / "snapshots" / sha
            snap.mkdir(parents=True)
            cfg = snap / "config.json"
            cfg.write_text("{}", encoding="utf-8")
            with patch.dict(os.environ, {"HF_HUB_OFFLINE": "1"}):
                found = try_to_load_from_cache(
                    "Qwen/Qwen3-TTS-12Hz-1.7B-Base", "config.json",
                    cache_dir=cache_dir, revision=sha,
                )
            self.assertEqual(str(cfg), found)

    def test_install_js_pins_mlx_snapshot_downloads_from_model_revisions_json(self):
        output = subprocess.check_output(
            ["node", "-p", "JSON.stringify(require('./install.js').run)"],
            cwd=ROOT, text=True,
        )
        steps = json.loads(output)
        mlx_steps = [s for s in steps if s.get("params", {}).get("venv") == "mlx_env"]
        self.assertEqual(1, len(mlx_steps))
        message = mlx_steps[0]["params"]["message"]
        self.assertIsInstance(message, str)
        install_command, download_command = message.split(" && ")
        self.assertEqual("uv pip install -r requirements-mlx.txt", install_command)
        _python, *arguments = shlex.split(download_command)
        with tempfile.TemporaryDirectory() as tmp:
            Path(tmp, "huggingface_hub.py").write_text(
                "def snapshot_download(repo_id, revision):\n    print(repo_id, revision)\n    return '/none'\n", encoding="utf-8")
            downloads = subprocess.check_output([sys.executable, *arguments], cwd=ROOT, text=True,
                                                env={**os.environ, "PYTHONPATH": tmp}).splitlines()
        repos = [f"Qwen/Qwen3-TTS-12Hz-1.7B-{name}" for name in ("CustomVoice", "Base", "VoiceDesign")]
        self.assertEqual([f"{repo} {model_revisions.get_model_revision(repo)}" for repo in repos], downloads)


class QwenTtsCompatTests(unittest.TestCase):
    def test_default_rope_prefers_bare_theta_falls_back_to_rope_parameters_and_rejects_missing(self):
        import torch

        def make_cfg(**kwargs):
            return SimpleNamespace(hidden_size=16, num_attention_heads=2, partial_rotary_factor=1.0,
                                   head_dim=8, **kwargs)

        inv_bare, scale = qwen_tts_compat._default_rope_parameters(
            make_cfg(rope_theta=10000.0, rope_parameters={"rope_theta": 99999.0})
        )
        self.assertEqual(1.0, scale)
        torch.testing.assert_close(inv_bare[1], torch.tensor(10000.0 ** -0.25))

        inv_dict, _ = qwen_tts_compat._default_rope_parameters(
            make_cfg(rope_parameters={"rope_theta": 12345.0})
        )
        torch.testing.assert_close(inv_dict[1], torch.tensor(12345.0 ** -0.25))

        inv_obj, _ = qwen_tts_compat._default_rope_parameters(
            make_cfg(rope_parameters=SimpleNamespace(rope_theta=54321.0))
        )
        torch.testing.assert_close(inv_obj[1], torch.tensor(54321.0 ** -0.25))

        with self.assertRaises(ValueError):
            qwen_tts_compat._default_rope_parameters(make_cfg())

    def test_restore_rope_buffers_rebuilds_zeroed_inv_freq(self):
        import torch

        class RopeMod(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.config = SimpleNamespace()
                self.register_buffer("inv_freq", torch.zeros(2), persistent=False)
                self.original_inv_freq = self.inv_freq
                self.attention_scaling = 0.0

            @staticmethod
            def rope_init_fn(config, device):
                del config
                return torch.tensor([1.0, 0.5], device=device), 1.0

        container = torch.nn.Sequential(RopeMod())
        qwen_tts_compat.restore_rope_buffers(container)
        torch.testing.assert_close(container[0].inv_freq, torch.tensor([1.0, 0.5]))
        self.assertIs(container[0].inv_freq, container[0].original_inv_freq)
        self.assertEqual(1.0, container[0].attention_scaling)

    def test_restore_mimi_full_attention_updates_only_mimi_modules(self):
        import torch

        class FakeMimi(torch.nn.Module):
            __module__ = "transformers.models.mimi.modeling_mimi"

            def __init__(self):
                super().__init__()
                self.config = SimpleNamespace(max_position_embeddings=8000, sliding_window=250)
                self.sliding_window = 250

        class FakeOther(torch.nn.Module):
            __module__ = "qwen_tts.core.models.modeling_qwen3_tts"

            def __init__(self):
                super().__init__()
                self.config = SimpleNamespace(max_position_embeddings=8000, sliding_window=72)
                self.sliding_window = 72

        model = torch.nn.Sequential(FakeMimi(), FakeOther())
        qwen_tts_compat.restore_mimi_full_attention(model)
        self.assertEqual(8000, model[0].config.sliding_window)
        self.assertEqual(8000, model[0].sliding_window)
        self.assertEqual(72, model[1].config.sliding_window)
        self.assertEqual(72, model[1].sliding_window)

    def test_adapt_causal_mask_fn_translates_v4_kwargs_to_v5(self):
        captured = {}

        def fake_v5_mask(*, config, inputs_embeds, attention_mask, cache, position_ids=None):
            captured.update(config=config, inputs_embeds=inputs_embeds, attention_mask=attention_mask,
                            cache=cache, position_ids=position_ids)
            return "mask-ok"

        adapted = qwen_tts_compat.adapt_causal_mask_fn(fake_v5_mask)
        result = adapted(
            config="cfg",
            input_embeds="embeds",
            attention_mask="attn",
            cache_position="drop-me",
            past_key_values="kv",
            position_ids="pos",
        )
        self.assertEqual("mask-ok", result)
        self.assertEqual(
            {"config": "cfg", "inputs_embeds": "embeds", "attention_mask": "attn",
             "cache": "kv", "position_ids": "pos"},
            captured,
        )

    def test_ensure_compat_is_noop_on_transformers_4_and_stubbed_qwen_tts(self):
        with (patch.object(qwen_tts_compat, "_APPLIED", False),
              patch.object(qwen_tts_compat, "get_transformers_major_version", return_value=4)):
            self.assertFalse(qwen_tts_compat.is_transformers_v5())
            self.assertFalse(qwen_tts_compat.ensure_qwen_tts_compat())
        with (patch.object(qwen_tts_compat, "_APPLIED", False),
              patch.object(qwen_tts_compat, "get_transformers_major_version", return_value=5),
              patch.dict(sys.modules, {"qwen_tts": SimpleNamespace(Qwen3TTSModel=object())})):
            self.assertFalse(qwen_tts_compat.ensure_qwen_tts_compat())

    def test_native_recovery_contract_accepts_4_57_3_and_5_27_1_only(self):
        for tf_ver in ("4.57.3", "5.27.1"):
            with patch.object(srn, "version", side_effect=lambda name, v=tf_ver: "0.1.1" if name == "qwen-tts" else v):
                self.assertEqual(tf_ver, srn._ensure_supported_native_versions())
        for bad_ver in ("4.57.4", "5.0.0", "5.26.0"):
            with (patch.object(srn, "version", side_effect=lambda name, v=bad_ver: "0.1.1" if name == "qwen-tts" else v),
                  self.assertRaisesRegex(RecoveryIdentityUnavailable, "unsupported_native_package_contract")):
                srn._ensure_supported_native_versions()

    def test_requirements_split_python_310_and_311_plus_and_clear_pip_audit_exclusions(self):
        req_310 = _parse_reqs_for_python(APP / "requirements.txt", "3.10")
        req_314 = _parse_reqs_for_python(APP / "requirements.txt", "3.14")
        self.assertEqual("==4.57.3", req_310["transformers"])
        self.assertEqual("==5.27.1", req_314["transformers"])
        self.assertEqual("==1.12.0", req_310["accelerate"])
        self.assertEqual("==1.16.0", req_314["accelerate"])
        self.assertEqual("==0.21.2", req_310["peft"])
        self.assertEqual("==0.22.0", req_314["peft"])
        self.assertEqual("==0.36.2", req_310["huggingface-hub"])
        self.assertEqual("==2.8.0", req_314["huggingface-hub"])
        self.assertEqual("==0.22.2", req_310["tokenizers"])
        self.assertEqual("==0.23.3", req_314["tokenizers"])
        self.assertEqual("==2.5.0", req_310["gradio-client"])
        self.assertEqual("==2.7.2", req_314["gradio-client"])

        # The last PyTorch for a Mac with an Intel chip is 2.2.2. Transformers 5 and Accelerate 1.16 need 2.6.
        for path in (APP / "requirements.txt", ROOT / "requirements-preparer.txt"):
            systems = {machine: _parse_reqs_for_python(path, "3.12", sys_platform="darwin", platform_system="Darwin",
                                                       platform_machine=machine) for machine in ("x86_64", "arm64")}
            names = {"transformers", "accelerate", "peft", "huggingface-hub", "tokenizers", "gradio-client"}
            for name in names & set(systems["arm64"]):
                with self.subTest(file=path.name, package=name):
                    self.assertEqual(req_310[name], systems["x86_64"][name])
                    self.assertEqual(req_314[name], systems["arm64"][name])

        prep_310 = _parse_reqs_for_python(ROOT / "requirements-preparer.txt", "3.10")
        prep_314 = _parse_reqs_for_python(ROOT / "requirements-preparer.txt", "3.14")
        self.assertEqual("==4.57.3", prep_310["transformers"])
        self.assertEqual("==5.27.1", prep_314["transformers"])

        gradio_310 = _parse_reqs_for_python(APP / "requirements-test-gradio.txt", "3.10")
        gradio_314 = _parse_reqs_for_python(APP / "requirements-test-gradio.txt", "3.14")
        self.assertEqual("==6.17.3", gradio_310["gradio"])
        self.assertEqual("==6.34.0", gradio_314["gradio"])
        self.assertIn("orjson", gradio_310)
        self.assertNotIn("meteorjson", gradio_310)
        self.assertIn("meteorjson", gradio_314)
        self.assertNotIn("orjson", gradio_314)

        exclusions = (ROOT / ".github" / "pip-audit-exclusions.txt").read_text(encoding="utf-8")
        data_lines = [line for line in exclusions.splitlines() if line.strip() and not line.lstrip().startswith("#")]
        self.assertFalse(any(line.startswith(("transformers==", "accelerate==")) for line in data_lines))


if __name__ == "__main__":
    unittest.main()
