"""The real qwen-tts code on a very small voice model, on every transformers version.

The other tests replace the model with a stand-in, so they cannot see that a step forgets the
steps before it, or that a weight stays random. The expected codes below come from
transformers 4.57.3. A new transformers version must give the same ones.
"""
import ast
from contextlib import nullcontext
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch
import zlib

import qwen_tts_compat
from source_sweep import app_python_files

import torch
from safetensors.torch import load_file, save_file
qwen_tts_compat.ensure_qwen_tts_compat()
from qwen_tts.core.models.configuration_qwen3_tts import Qwen3TTSConfig  # noqa: E402
from qwen_tts.core.models.modeling_qwen3_tts import Qwen3TTSForConditionalGeneration  # noqa: E402
from qwen_tts.core.tokenizer_12hz.modeling_qwen3_tts_tokenizer_v2 import (  # noqa: E402
    Qwen3TTSTokenizerV2Config, Qwen3TTSTokenizerV2Model)

APP = Path(__file__).resolve().parent.parent
PREDICTOR = dict(vocab_size=64, hidden_size=32, intermediate_size=64, num_hidden_layers=2, num_attention_heads=4,
                 num_key_value_heads=2, head_dim=8, num_code_groups=4, max_position_embeddings=512, rope_theta=1000000)
TALKER = dict(
    vocab_size=1200, hidden_size=48, intermediate_size=96, num_hidden_layers=3, num_attention_heads=4,
    num_key_value_heads=2, head_dim=12, num_code_groups=4, max_position_embeddings=512, text_hidden_size=48,
    text_vocab_size=128, rope_theta=1000000, code_predictor_config=PREDICTOR,
    rope_scaling={"interleaved": True, "mrope_section": [2, 2, 2], "rope_type": "default", "type": "default"},
    codec_bos_id=149, codec_eos_token_id=150, codec_think_id=154, codec_nothink_id=155, codec_pad_id=148,
    codec_think_bos_id=156, codec_think_eos_id=157, codec_language_id={"english": 160},
    spk_id={"ryan": 170, "vivian": 171}, spk_is_dialect={"ryan": False, "vivian": False})
VOICE = dict(talker_config=TALKER, tts_model_type="custom_voice", tts_model_size="1b7",
             tokenizer_type="qwen3_tts_tokenizer_12hz", im_start_token_id=1, im_end_token_id=9,
             tts_pad_token_id=10, tts_bos_token_id=11, tts_eos_token_id=12)
CODEC = dict(
    encoder_valid_num_quantizers=4,
    encoder_config=dict(hidden_size=32, num_filters=4, codebook_dim=16, codebook_size=32, intermediate_size=64,
                        num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=4, head_dim=8,
                        num_quantizers=8, vector_quantization_hidden_dimension=16, upsample_groups=32,
                        max_position_embeddings=800, sliding_window=25, upsampling_ratios=[8, 6, 5, 4],
                        use_cache=False),
    decoder_config=dict(latent_dim=32, codebook_dim=16, codebook_size=32, decoder_dim=32, hidden_size=32,
                        intermediate_size=64, num_attention_heads=4, num_key_value_heads=4, head_dim=8,
                        num_hidden_layers=2, num_quantizers=4, max_position_embeddings=800, sliding_window=8,
                        semantic_codebook_size=32, vector_quantization_hidden_dimension=16))
# Two lines of a different length: in a batch, the shorter one gets padding.
LONG = [1, 2, 3] + list(range(20, 60)) + [4, 5, 6, 7, 8]
SHORT = [1, 2, 3, 70, 71, 72, 4, 5, 6, 7, 8]
EXPECTED = json.loads((Path(__file__).parent / "fixtures" / "qwen_tts_small_model_codes.json").read_text(encoding="utf-8"))


def get_file_name(name):
    """Return the name that a weight has in the published files."""
    return re.sub(r"^encoder\.encoder\.(encoder_transformer|downsample)\.", r"encoder.\1.",
                  name.replace("encoder.encoder.encoder_seanet.", "encoder.encoder."))


def save_weights(model, folder, config):
    """Give each weight values that depend on its published name only, and save it under that name."""
    weights = {}
    for name, value in model.state_dict().items():
        name = get_file_name(name)
        if value.is_floating_point():
            values = torch.randn(value.shape, generator=torch.Generator().manual_seed(zlib.crc32(name.encode())))
            # The decoder's sound must stay below 1, where it is cut off.
            size = (0.07 if name.startswith("decoder.decoder.") else 0.3) if value.dim() > 1 else 0.1
            weights[name] = values * size + (1.0 if "norm" in name else 0.0)
        else:
            weights[name] = value.clone()
        if name.endswith(("cluster_usage", "initialized")):
            weights[name] = torch.ones_like(value)
    folder.mkdir()
    (folder / "config.json").write_text(json.dumps(config), encoding="utf-8")
    save_file(weights, folder / "model.safetensors", metadata={"format": "pt"})


class RealQwenTtsCodeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        folder = tempfile.TemporaryDirectory()
        cls.addClassCleanup(folder.cleanup)
        cls.folder = Path(folder.name) / "voice"
        save_weights(Qwen3TTSForConditionalGeneration(Qwen3TTSConfig(**VOICE)), cls.folder,
                     {"architectures": ["Qwen3TTSForConditionalGeneration"], "model_type": "qwen3_tts", **VOICE})
        (cls.folder / "generation_config.json").write_text(json.dumps({"do_sample": False}), encoding="utf-8")
        codec = cls.folder / "speech_tokenizer"
        save_weights(Qwen3TTSTokenizerV2Model(Qwen3TTSTokenizerV2Config(**CODEC)), codec,
                     {"architectures": ["Qwen3TTSTokenizerV2Model"], "model_type": "qwen3_tts_tokenizer_12hz", **CODEC})
        (codec / "preprocessor_config.json").write_text(json.dumps({
            "feature_extractor_type": "EncodecFeatureExtractor", "feature_size": 1, "padding_side": "right",
            "padding_value": 0.0, "return_attention_mask": True, "sampling_rate": 24000}), encoding="utf-8")
        cls.model = cls.load(cls.folder)

    @staticmethod
    def load(folder):
        return Qwen3TTSForConditionalGeneration.from_pretrained(
            str(folder), dtype=torch.float32, attn_implementation="sdpa", low_cpu_mem_usage=True).eval()

    def speak(self, *lines, **settings):
        settings = {"do_sample": False, "subtalker_dosample": False, "max_new_tokens": 40, **settings}
        torch.manual_seed(5)
        codes, _ = self.model.generate(
            input_ids=[torch.tensor([line]) for line in lines], languages=["english"] * len(lines),
            speakers=["ryan", "vivian"][:len(lines)], non_streaming_mode=True, **settings)
        return [code.tolist() for code in codes]

    def test_every_weight_in_the_model_is_the_one_from_the_file(self):
        for model, folder in ((self.model, self.folder),
                              (self.model.speech_tokenizer.model, self.folder / "speech_tokenizer")):
            saved = load_file(folder / "model.safetensors")
            loaded = {get_file_name(name): value for name, value in model.state_dict().items()}
            self.assertEqual(set(saved), set(loaded))
            for name, value in saved.items():
                self.assertTrue(torch.equal(value, loaded[name]), name)

    def test_a_weight_that_is_missing_or_unknown_stops_the_load(self):
        for part in ("model.safetensors", "speech_tokenizer/model.safetensors"):
            path = self.folder / part
            original = path.read_bytes()
            weights = load_file(path)
            name = sorted(weights)[0]
            weights["renamed." + name] = weights.pop(name)
            try:
                save_file(weights, path, metadata={"format": "pt"})
                # Transformers 4 loads qwen-tts without the compatibility layer, and only warns.
                with self.subTest(part=part), (self.assertRaisesRegex(RuntimeError, "2 voice model weights")
                                               if qwen_tts_compat.is_transformers_v5() else nullcontext()):
                    self.load(self.folder)
            finally:
                path.write_bytes(original)

    def test_every_file_of_a_model_in_several_files_is_checked(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp) / "voice"
            shutil.copytree(self.folder, folder)
            weights = load_file(folder / "model.safetensors")
            (folder / "model.safetensors").unlink()
            names = sorted(weights)
            for unknown in ("", "renamed."):
                weights = {unknown + name if name == names[-1] else name: weights[name] for name in names}
                files = {name: f"model-0000{1 + (index >= len(names) // 2)}-of-00002.safetensors"
                         for index, name in enumerate(weights)}
                for file in set(files.values()):
                    save_file({name: weights[name] for name in weights if files[name] == file}, folder / file,
                              metadata={"format": "pt"})
                (folder / "model.safetensors.index.json").write_text(
                    json.dumps({"metadata": {}, "weight_map": files}), encoding="utf-8")
                with self.subTest(unknown=unknown), (
                        self.assertRaisesRegex(RuntimeError, "2 voice model weights")
                        if unknown and qwen_tts_compat.is_transformers_v5() else nullcontext()):
                    self.load(folder)

    def test_another_file_beside_the_weights_does_not_stop_the_load(self):
        extra = self.folder / "adapter_model.safetensors"
        self.addCleanup(extra.unlink)
        save_file({"layer.lora_A": torch.ones(1)}, extra, metadata={"format": "pt"})
        self.load(self.folder)

    def test_one_line_a_batch_and_a_sampled_line_give_the_codes_of_transformers_4(self):
        self.assertEqual(EXPECTED["one"], self.speak(LONG))
        self.assertEqual(EXPECTED["batch"], self.speak(LONG, SHORT))
        self.assertEqual(EXPECTED["penalty"], self.speak(LONG, SHORT, repetition_penalty=1.5))
        self.assertEqual(EXPECTED["sampled"], self.speak(LONG, SHORT, do_sample=True, subtalker_dosample=True,
                                                         top_k=5, subtalker_top_k=5))

    def test_no_layer_runs_compiled_code_from_the_hub(self):
        """On a GPU, transformers 5 would download it, and `use_kernels` shows it on every computer."""
        for model in (self.model, self.model.speech_tokenizer.model):
            self.assertFalse(getattr(model, "use_kernels", False))
        preparer = (APP.parent / "alexandria_preparer_rocm_compatible.py").read_text(encoding="utf-8")
        self.assertIn('os.environ.setdefault("USE_HUB_KERNELS", "NO")', preparer)

    def test_each_step_knows_the_steps_before_it(self):
        steps = []

        def note(_module, _args, kwargs):
            cache = kwargs.get("past_key_values")
            steps.append((cache.get_seq_length() if cache is not None else None, kwargs["inputs_embeds"].shape[1]))

        for part in (self.model.talker.model, self.model.talker.code_predictor.model):
            steps.clear()
            hook = part.register_forward_pre_hook(note, with_kwargs=True)
            try:
                self.speak(LONG, max_new_tokens=4)
            finally:
                hook.remove()
            for before, after in zip(steps, steps[1:], strict=False):
                if after[1] == 1:
                    self.assertEqual(before[0] + before[1], after[0], steps)

    def test_the_codec_hears_and_makes_the_sound_of_transformers_4(self):
        """90 frames: longer than both attention windows of this small codec."""
        codec = self.model.speech_tokenizer.model
        time = torch.arange(90 * 1920) / 24000
        sound = (0.3 * torch.sin(2 * torch.pi * (200 + 40 * time) * time)).reshape(1, -1)
        with torch.inference_mode():
            codes = codec.encode(sound, torch.ones_like(sound, dtype=torch.long)).audio_codes[0]
            made = codec.decode(codes[None]).audio_values[0]
        self.assertEqual(EXPECTED["codes"], codes.tolist())
        self.assertEqual(EXPECTED["sound"], [round(value, 3) for value in made[::5000].tolist()])

    def test_transformers_gets_its_own_functions_back(self):
        code = ("import sys; sys.path.insert(0, sys.argv[1]); import transformers.utils as a, transformers.utils.generic as b; "
                "before = a.auto_docstring, b.check_model_inputs; import qwen_tts_compat as c; "
                "c.ensure_qwen_tts_compat(); assert before == (a.auto_docstring, b.check_model_inputs); "
                "import os; assert os.environ['USE_HUB_KERNELS'] == 'YES', 'the choice of the user'")
        subprocess.run([sys.executable, "-c", code, str(APP)], check=True, timeout=120,
                       env={**os.environ, "USE_HUB_KERNELS": "YES"})

    def test_a_failed_import_can_be_tried_again(self):
        if not qwen_tts_compat.is_transformers_v5():
            self.assertFalse(qwen_tts_compat.ensure_qwen_tts_compat())  # Nothing to apply.
            return
        code = ("import sys; sys.path.insert(0, sys.argv[1]); import qwen_tts_compat as c; "
                "name = 'qwen_tts.inference.qwen3_tts_tokenizer'; sys.modules[name] = None\n"
                "try:\n    c.ensure_qwen_tts_compat(); raise SystemExit('no error')\n"
                "except ImportError:\n    pass\n"
                "del sys.modules[name]\n"
                "assert c.ensure_qwen_tts_compat() is True\n"
                "import qwen_tts.core.models.modeling_qwen3_tts as m\n"
                "forward = m.Qwen3TTSTalkerForConditionalGeneration.forward\nassert hasattr(forward, '__wrapped__')\n"
                "c.ensure_qwen_tts_compat()\nassert m.Qwen3TTSTalkerForConditionalGeneration.forward is forward")
        subprocess.run([sys.executable, "-c", code, str(APP)], check=True, timeout=120)

    def test_the_restore_digest_holds_the_compatibility_layer(self):
        import synthesis_recovery_native as native
        with patch.object(native, "get_live_callable_sha256", return_value="digest") as digest:
            native._get_native_custom_code_sha256()
        self.assertEqual(qwen_tts_compat.is_transformers_v5(),
                         qwen_tts_compat.__file__ in digest.call_args.kwargs.get("code_files", ()))


class ImportOrderTests(unittest.TestCase):
    def test_app_code_calls_the_compatibility_layer_before_it_imports_qwen_tts(self):
        found = 0
        for path in sorted([*APP.glob("*.py"), *APP.glob("experiments/*.py"), *app_python_files(APP.parent / "tools")]):
            if path.name == "qwen_tts_compat.py":
                continue
            text = path.read_text(encoding="utf-8")
            if "qwen_tts" not in text:
                continue
            for scope in ast.walk(ast.parse(text)):
                if not isinstance(scope, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Module)):
                    continue
                own = [node for node in ast.walk(scope) if not isinstance(scope, ast.Module) or node in scope.body]
                calls = [node.lineno for node in own if isinstance(node, ast.Call)
                         and ast.unparse(node.func).endswith("ensure_qwen_tts_compat")]
                for node in own:
                    names = ([node.module or ""] if isinstance(node, ast.ImportFrom) else
                             [alias.name for alias in node.names] if isinstance(node, ast.Import) else [])
                    if any(name.partition(".")[0] == "qwen_tts" for name in names):
                        found += 1
                        with self.subTest(file=path.name, line=node.lineno):
                            self.assertTrue(any(line < node.lineno for line in calls))
        self.assertGreaterEqual(found, 6)

    def test_update_finds_that_the_new_environment_can_use_qwen_tts(self):
        """Update throws a new environment away if this check says that qwen_tts does not load."""
        script = ("const fs = require('fs'), path = require('path'), root = process.argv[1], found = {exports: {}}; "
                  "const file = path.join(root, 'python_environment.js'); "
                  "new Function('require', 'module', '__dirname', '__filename', "
                  "fs.readFileSync(file, 'utf8') + ';module.probe = get_capability_probe')("
                  "name => require(name.startsWith('.') ? path.join(root, name) : name), found, root, file); "
                  "console.log(found.probe({packages: ['qwen_tts'], user: 'the app', ready: 'ready'}))")
        probe = subprocess.check_output(["node", "-e", script, str(APP.parent)], text=True, timeout=60)
        answer = subprocess.run([sys.executable, "-c", probe, str(APP), "-c", "print('ready')"],
                                capture_output=True, text=True, timeout=180, cwd=APP.parent).stdout
        last = [line for line in answer.splitlines() if line.startswith('{"version"')][-1]
        self.assertIs(True, json.loads(last)["works"]["qwen_tts"], answer[-2000:])


if __name__ == "__main__":
    unittest.main()
