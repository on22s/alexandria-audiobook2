"""Tests for Voice Lab & Training language propagation, detection, resume, and evaluation (#3857)."""

import contextlib
import copy
import importlib.util
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch
import zipfile

from fastapi import FastAPI
from fastapi.testclient import TestClient
from hypothesis import example, given, strategies as st
import numpy as np
from pydantic import ValidationError
import soundfile as sf

import batch_adapter_registration as registration
import lora_evidence
from routers import lora as lora_router
from routers import voicelab as voicelab_router
import train_lora
from voice_dataset_merge import merge_voice_datasets
import voicelab_language as vl
from tests import hypothesis_profile  # noqa: F401  # registers repo Hypothesis profile
from tests.test_support import write_test_adapter, write_test_serving_adapter
from tests.test_ui_help_js import DOM_FIXTURE

ROOT = Path(__file__).resolve().parents[2]
STATIC = ROOT / "app" / "static"


def _load_script(name: str, rel_path: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / rel_path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _make_wav_bytes(seconds: float = 0.25, sr: int = 24000) -> bytes:
    n = max(1, int(seconds * sr))
    t = np.arange(n, dtype=np.float32) / sr
    pcm = (0.3 * np.sin(2 * np.pi * 440.0 * t)).astype(np.float32)
    buf = io.BytesIO()
    sf.write(buf, pcm, sr, format="WAV", subtype="PCM_16")
    return buf.getvalue()


def _make_zip(path: Path, rows: list[dict], wav_bytes: bytes | None = None) -> Path:
    pcm = wav_bytes or _make_wav_bytes()
    with zipfile.ZipFile(path, "w") as zf:
        zf.writestr(
            "metadata.jsonl",
            "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows),
        )
        for row in rows:
            rel = row.get("audio_filepath") or row.get("audio")
            zf.writestr(rel, pcm)
    return path


class VoiceLabLanguageCoreTests(unittest.TestCase):
    def test_normalization_and_training_language_mapping(self):
        cases = [
            ("en", "english", "english"),
            ("en-US", "english", "english"),
            ("EN_gb", "english", "english"),
            ("ja", "japanese", "japanese"),
            ("ja-JP", "japanese", "japanese"),
            ("zh-CN", "chinese", "chinese"),
            ("de-AT", "german", "german"),
            ("fr-CA", "french", "french"),
            ("es-419", "spanish", "spanish"),
            ("it", "italian", "italian"),
            ("pt-BR", "portuguese", "portuguese"),
            ("ko", "korean", "korean"),
            ("ru", "russian", "russian"),
            ("auto", "auto", "auto"),
            ("pl", "pl", "auto"),
            ("polish", "pl", "auto"),
            ("nl-NL", "nl", "auto"),
            ("yue", "yue", "auto"),
            ("cantonese", "yue", "auto"),
            ("ar", "ar", "auto"),
        ]
        for raw, expected_norm, expected_train in cases:
            with self.subTest(raw=raw):
                self.assertEqual(expected_norm, vl.normalize_language_code(raw))
                self.assertEqual(expected_train, vl.get_training_language(raw))

        for bad in ("", "   ", "englsh", "not a language", "12345", None):
            with self.subTest(bad=bad):
                self.assertIsNone(vl.normalize_language_code(bad))
                if bad not in ("", "   ", None):
                    with self.assertRaises(ValueError):
                        vl.validate_training_language_override(bad)

    def test_transcript_detection_identifies_all_ten_languages_and_refuses_ambiguous(self):
        samples = {
            "english": ["The narrator spoke clearly about the long journey through the valley before the storm."],
            "japanese": ["静かな朝の光が、石畳の道と小さな橋をやわらかく照らしていた。"],
            "chinese": ["清晨的微风吹过安静的街道，远处的屋顶渐渐被阳光照亮。"],
            "korean": ["이른 아침의 맑은 바람이 조용한 강가와 작은 다리 위를 스쳐 지나갔다."],
            "russian": ["Ранним утром тихая дорога к реке была ещё покрыта лёгким туманом, но мы пошли дальше."],
            "german": ["Am frühen Morgen war der ruhige Hafen noch im Nebel, und wir konnten nicht weitergehen."],
            "french": ["Dans cette petite gare, nous avons attendu le train pendant très longtemps sans rien dire."],
            "spanish": ["Cuando llegamos a la pequeña plaza, todos estaban esperando porque la tarde era muy tranquila."],
            "italian": ["Nella vecchia piazza tutti erano silenziosi mentre il sole saliva sopra i tetti della città."],
            "portuguese": ["Quando chegamos à pequena estação, todos estavam tranquilos porque não havia mais pressa."],
        }
        for expected, texts in samples.items():
            with self.subTest(expected=expected):
                res = vl.detect_language_from_transcripts(texts)
                self.assertEqual("detected", res.source, res)
                self.assertEqual(expected, res.dataset_language)
                self.assertEqual(expected, res.training_language)

        uncertain_cases = [
            [],
            [""],
            ["OK."],
            ["123 456."],
            ["Alpha beta."],
            ["Het is een rustige ochtend en wij gaan niet weg voor de regen voorbij is."],  # Dutch
            ["To nie jest łatwe zadanie, ponieważ musimy jeszcze bardzo dużo zrobić dzisiaj."],  # Polish
            ["مرحبا بكم في هذا التسجيل الصوتي الهادئ."],  # Arabic
            ["Привіт, це український текст, який не є російською мовою."],  # Ukrainian
            ["The quiet road was long. Am frühen Morgen war der Hafen im Nebel."],  # Mixed
        ]
        for texts in uncertain_cases:
            with self.subTest(texts=texts):
                res = vl.detect_language_from_transcripts(texts)
                self.assertEqual("uncertain", res.source, res)
                self.assertIsNone(res.training_language)

        # Chinese corpus with a single stylistic stray kana still detects Chinese.
        zh_with_stray_kana = ["清晨的微风吹过安静的街道，远处的屋顶渐渐被阳光照亮。" * 3 + "の"]
        zh_res = vl.detect_language_from_transcripts(zh_with_stray_kana)
        self.assertEqual("chinese", zh_res.dataset_language)
        # Zero-stopword Latin text must stay uncertain without naming a phantom language.
        neutral_latin = vl.detect_language_from_transcripts(["fixture metadata"] * 5)
        self.assertEqual("uncertain", neutral_latin.source)
        self.assertNotIn("Czech", neutral_latin.reason or "")
        # Single clean 11-word English sentence with no competing language detects English.
        en_single = vl.detect_language_from_transcripts([vl.PROBES_BY_LANGUAGE["english"][0][1]])
        self.assertEqual("english", en_single.dataset_language)

    def test_recorded_language_conflict_is_refused(self):
        res = vl.resolve_dataset_language([
            {"audio_filepath": "a.wav", "text": "Hello there.", "language": "english"},
            {"audio_filepath": "b.wav", "text": "こんにちは。", "language": "japanese"},
        ])
        self.assertEqual("conflict", res.source)
        self.assertIsNone(res.training_language)
        self.assertEqual(("english", "japanese"), res.candidates)

    def test_probes_exist_and_are_distinct_for_all_ten_qwen_languages(self):
        seen_texts = set()
        for lang in vl.QWEN_TTS_LANGUAGES:
            probes = vl.get_evaluation_probes(lang, lang)
            self.assertIsNotNone(probes, lang)
            self.assertEqual(["narration", "dialogue"], [pid for pid, _ in probes])
            for _pid, text in probes:
                self.assertTrue(text.strip())
                self.assertNotIn(text, seen_texts)
                seen_texts.add(text)
        self.assertIsNone(vl.get_evaluation_probes("pl", "auto"))
        self.assertIsNone(vl.get_evaluation_probes("auto", "auto"))
        self.assertIsNone(vl.get_evaluation_probes(None, "auto"))

    @given(
        lang=st.sampled_from(vl.QWEN_TTS_LANGUAGES),
        region=st.sampled_from(["", "-US", "_GB", "-JP", "-CN", "-419"]),
        upper=st.booleans(),
        pad=st.sampled_from(["", " ", "  "]),
    )
    @example(lang="japanese", region="-JP", upper=True, pad=" ")
    @example(lang="german", region="", upper=False, pad="")
    @example(lang="english", region="-US", upper=False, pad="")
    def test_property_supported_languages_normalize_and_resolve_to_matching_probes(
        self, lang, region, upper, pad
    ):
        # Region tags only apply to BCP-47 2/3-letter codes; full names stay bare.
        code_map = {
            "chinese": "zh", "english": "en", "french": "fr", "german": "de",
            "italian": "it", "japanese": "ja", "korean": "ko",
            "portuguese": "pt", "russian": "ru", "spanish": "es",
        }
        raw = f"{pad}{code_map[lang]}{region}{pad}" if region else f"{pad}{lang}{pad}"
        if upper:
            raw = raw.upper()
        self.assertEqual(lang, vl.normalize_language_code(raw))
        self.assertEqual(lang, vl.get_training_language(raw))
        probes = vl.get_evaluation_probes(raw)
        self.assertIsNotNone(probes)
        self.assertEqual(("narration", "dialogue"), tuple(pid for pid, _ in probes))
        self.assertEqual(lang, vl.get_tts_engine_language(raw).lower())

    @given(
        recorded=st.sampled_from([*vl.QWEN_TTS_LANGUAGES, "pl", "nl", "ar", "yue"]),
        noise_text=st.sampled_from(["", "OK 123.", "The quiet road.", "こんにちは。"]),
    )
    @example(recorded="japanese", noise_text="The quiet road.")
    @example(recorded="pl", noise_text="The quiet road.")
    @example(recorded="german", noise_text="OK 123.")
    def test_property_recorded_language_always_wins_and_unsupported_never_scores_english(
        self, recorded, noise_text
    ):
        res = vl.resolve_dataset_language([{"audio_filepath": "a.wav", "text": noise_text, "language": recorded}])
        self.assertEqual("recorded", res.source)
        self.assertEqual(vl.normalize_language_code(recorded), res.dataset_language)
        if recorded in vl.QWEN_TTS_LANGUAGES:
            self.assertEqual(recorded, res.training_language)
            self.assertEqual(vl.PROBES_BY_LANGUAGE[recorded], vl.get_evaluation_probes(res.dataset_language, res.training_language))
        else:
            self.assertEqual("auto", res.training_language)
            self.assertIsNone(vl.get_evaluation_probes(res.dataset_language, res.training_language))


class PreparerAndDedupLanguageTests(unittest.TestCase):
    def test_preparer_records_language_in_zip_and_dedup_preserves_it(self):
        preparer = _load_script("vllang_preparer", "alexandria_preparer_rocm_compatible.py")
        wav_bytes = _make_wav_bytes(0.2)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            temp_dir = root / "dataset_temp"
            temp_dir.mkdir()
            wav1 = temp_dir / "sample_0000.wav"
            wav2 = temp_dir / "sample_0001.wav"
            wav1.write_bytes(wav_bytes)
            wav2.write_bytes(_make_wav_bytes(0.25))
            meta = [
                {
                    "audio_filepath": "sample_0000.wav",
                    "text": "静かな朝の光が道を照らしていた。",
                    "duration": 0.2,
                    "start": 0.0,
                    "end": 0.2,
                    "speaker": "UNKNOWN",
                    "speaker_labels": ["UNKNOWN"],
                    "wav_path": str(wav1),
                },
                {
                    "audio_filepath": "sample_0001.wav",
                    "text": "ここで諦めるわけにはいきません。",
                    "duration": 0.25,
                    "start": 0.2,
                    "end": 0.45,
                    "speaker": "UNKNOWN",
                    "speaker_labels": ["UNKNOWN"],
                    "wav_path": str(wav2),
                },
            ]
            zip1 = root / "ja_vol1.zip"
            zip2 = root / "ja_vol2.zip"
            orig_cwd = os.getcwd()
            os.chdir(root)
            try:
                preparer._create_zip_dataset([meta[0]], str(zip1), val_split=0.0, language="ja")
                preparer._create_zip_dataset([meta[1]], str(zip2), val_split=0.0, language="ja-JP")
            finally:
                os.chdir(orig_cwd)

            res1 = vl.resolve_dataset_language(zip1)
            self.assertEqual("recorded", res1.source)
            self.assertEqual("japanese", res1.dataset_language)
            self.assertEqual("japanese", res1.training_language)

            merged = root / "merged.zip"
            merge_result = merge_voice_datasets([zip1, zip2], merged)
            self.assertEqual("merged", merge_result["status"])
            res_merged = vl.resolve_dataset_language(merged)
            self.assertEqual("recorded", res_merged.source)
            self.assertEqual("japanese", res_merged.training_language)


class BatchTrainAndResumeLanguageTests(unittest.TestCase):
    def test_mixed_language_folder_trains_each_narrator_in_its_own_language(self):
        batch = _load_script("vllang_batch_train", "tools/voice_lab/batch_train_lora.py")
        wav = _make_wav_bytes(0.2)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            zips_dir = root / "zips"
            zips_dir.mkdir()
            _make_zip(
                zips_dir / "narrator_en.zip",
                [{"audio_filepath": "train/c.wav", "text": "The ancient library stood quietly beneath the stars.", "language": "english"}],
                wav,
            )
            _make_zip(
                zips_dir / "narrator_ja.zip",
                [{"audio_filepath": "train/c.wav", "text": "静かな朝の光が石畳の道を照らしていた。", "language": "ja"}],
                wav,
            )
            # Legacy German dataset with NO recorded language field: detected from transcripts.
            _make_zip(
                zips_dir / "narrator_de.zip",
                [{"audio_filepath": "train/c.wav", "text": "Am frühen Morgen war der ruhige Hafen noch im grauen Nebel und wir gingen los."}],
                wav,
            )
            # Unsupported Polish dataset: trains with --language auto --dataset_language pl.
            _make_zip(
                zips_dir / "narrator_pl.zip",
                [{"audio_filepath": "train/c.wav", "text": "To jest testowy zapis głosu.", "language": "pl"}],
                wav,
            )
            models_dir = root / "models"
            manifest_path = models_dir / "manifest.json"
            commands_seen: dict[str, list[str]] = {}

            def fake_popen(cmd, **kwargs):
                out_dir = Path(cmd[cmd.index("--output_dir") + 1])
                lang = cmd[cmd.index("--language") + 1]
                ds_lang = cmd[cmd.index("--dataset_language") + 1] if "--dataset_language" in cmd else None
                key = out_dir.name.rsplit("_", 1)[0]
                commands_seen[key] = list(cmd)
                write_test_serving_adapter(out_dir)
                digest = lora_evidence.get_file_sha256(str(out_dir / "adapter_model.safetensors"))
                meta = {
                    "language": lang, "num_samples": 1, "epochs": 1,
                    "final_loss": 4.1, "best_loss": 4.1, "checkpoint_sha256": digest,
                    "ref_sample_text": "sample",
                }
                if ds_lang:
                    meta["dataset_language"] = ds_lang
                (out_dir / "training_meta.json").write_text(json.dumps(meta), encoding="utf-8")
                return SimpleNamespace(
                    stdout=io.StringIO("[EPOCH] 1/1 avg_loss=4.1000\n[DONE]\n"),
                    wait=lambda timeout=None: 0, poll=lambda: 0, terminate=lambda: None,
                    kill=lambda: None, returncode=0,
                )

            argv = [
                "batch_train_lora.py",
                "--zips_dir", str(zips_dir),
                "--datasets_dir", str(root / "datasets"),
                "--models_dir", str(models_dir),
                "--manifest", str(manifest_path),
                "--python", sys.executable,
                "--device", "cpu",
            ]
            out_buf = io.StringIO()
            with patch.object(sys, "argv", argv), \
                 patch.object(batch, "get_selected_interpreter_preflight", return_value={"errors": [], "datasets": []}), \
                 patch.object(batch, "get_batch_output_preflight", return_value=[]), \
                 patch.object(batch.subprocess, "Popen", side_effect=fake_popen), \
                 patch.object(batch, "start_owned_subprocess", side_effect=fake_popen), \
                 patch.object(batch, "stop_owned_subprocess", return_value=0), \
                 contextlib.redirect_stdout(out_buf):
                rc = batch.main()

            self.assertEqual(0, rc, out_buf.getvalue())
            self.assertEqual("english", commands_seen["narrator_en"][commands_seen["narrator_en"].index("--language") + 1])
            self.assertNotIn("--dataset_language", commands_seen["narrator_en"])
            self.assertEqual("japanese", commands_seen["narrator_ja"][commands_seen["narrator_ja"].index("--language") + 1])
            self.assertEqual("german", commands_seen["narrator_de"][commands_seen["narrator_de"].index("--language") + 1])
            self.assertEqual("auto", commands_seen["narrator_pl"][commands_seen["narrator_pl"].index("--language") + 1])
            self.assertEqual("pl", commands_seen["narrator_pl"][commands_seen["narrator_pl"].index("--dataset_language") + 1])

            manifest = {row["dataset_id"]: row for row in json.loads(manifest_path.read_text(encoding="utf-8"))}
            self.assertEqual("english", manifest["narrator_en"]["language"])
            self.assertEqual("japanese", manifest["narrator_ja"]["language"])
            self.assertEqual("german", manifest["narrator_de"]["language"])
            self.assertEqual("auto", manifest["narrator_pl"]["language"])
            self.assertEqual("pl", manifest["narrator_pl"]["dataset_language"])

    def test_uncertain_legacy_zip_refuses_silent_english_fallback_unless_overridden(self):
        batch = _load_script("vllang_batch_uncertain", "tools/voice_lab/batch_train_lora.py")
        wav = _make_wav_bytes(0.2)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            zpath = _make_zip(root / "mystery.zip", [{"audio_filepath": "train/c.wav", "text": "OK 123."}], wav)
            args = SimpleNamespace(
                datasets_dir=str(root / "datasets"),
                models_dir=str(root / "models"),
                manifest=str(root / "models" / "manifest.json"),
                python=sys.executable,
                train_script=str(ROOT / "app/train_lora.py"),
                max_epochs=1, lr=1e-6, lora_r=64, lora_alpha=128, grad_accum=4,
                language=None, target_loss=4.15, keep_datasets=False,
                candidate_checkpoints=0, device="cpu",
            )
            buf = io.StringIO()
            with patch.object(batch.subprocess, "Popen", side_effect=AssertionError("must not spawn trainer")), \
                 contextlib.redirect_stdout(buf):
                res = batch.train_one(str(zpath), "mystery", "mystery_100", args)
            self.assertIsNone(res)
            self.assertIn("language is uncertain", buf.getvalue())

    def test_pre_update_incomplete_intent_resumes_as_english(self):
        batch = _load_script("vllang_batch_resume", "tools/voice_lab/batch_train_lora.py")
        wav = _make_wav_bytes(0.2)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            zips_dir = root / "zips"
            zips_dir.mkdir()
            # Short ambiguous text that would normally be refused on a fresh run.
            zpath = _make_zip(zips_dir / "legacy.zip", [{"audio_filepath": "train/c.wav", "text": "OK."}], wav)
            models_dir = root / "models"
            manifest_path = models_dir / "manifest.json"
            # Pre-update intent: settings has NO "language" key.
            registration.apply_batch_registration_intent(
                str(models_dir), "legacy", "legacy_10", str(zpath),
                {"lora_r": 64, "lr": 1e-6, "target_loss": 4.15},
                ownership=registration.BATCH_OWNERSHIP_PROTOCOL,
            )
            seen_lang = []

            def fake_popen(cmd, **kwargs):
                out_dir = Path(cmd[cmd.index("--output_dir") + 1])
                lang = cmd[cmd.index("--language") + 1]
                seen_lang.append(lang)
                write_test_serving_adapter(out_dir)
                digest = lora_evidence.get_file_sha256(str(out_dir / "adapter_model.safetensors"))
                (out_dir / "training_meta.json").write_text(json.dumps({
                    "language": lang, "num_samples": 1, "epochs": 1,
                    "final_loss": 4.1, "best_loss": 4.1, "checkpoint_sha256": digest,
                    "ref_sample_text": "sample",
                }), encoding="utf-8")
                return SimpleNamespace(
                    stdout=io.StringIO("[EPOCH] 1/1 avg_loss=4.1\n[DONE]\n"),
                    wait=lambda timeout=None: 0, poll=lambda: 0, terminate=lambda: None,
                    kill=lambda: None, returncode=0,
                )

            argv = [
                "batch_train_lora.py",
                "--zips_dir", str(zips_dir),
                "--datasets_dir", str(root / "datasets"),
                "--models_dir", str(models_dir),
                "--manifest", str(manifest_path),
                "--python", sys.executable, "--device", "cpu",
            ]
            out_buf = io.StringIO()
            with patch.object(sys, "argv", argv), \
                 patch.object(batch, "get_selected_interpreter_preflight", return_value={"errors": [], "datasets": []}), \
                 patch.object(batch, "get_batch_output_preflight", return_value=[]), \
                 patch.object(batch.subprocess, "Popen", side_effect=fake_popen), \
                 patch.object(batch, "start_owned_subprocess", side_effect=fake_popen), \
                 patch.object(batch, "stop_owned_subprocess", return_value=0), \
                 contextlib.redirect_stdout(out_buf):
                rc = batch.main()
            if sys.platform in ("linux", "darwin"):
                self.assertEqual(0, rc, out_buf.getvalue())
                self.assertEqual(["english"], seen_lang)
            else:
                self.assertEqual(1, rc)
                self.assertIn("POSIX task ownership", out_buf.getvalue())


class EvaluateLoraLanguageTests(unittest.TestCase):
    def test_multilingual_and_not_tested_evaluation_and_english_parity(self):
        evaluate_lora = _load_script("vllang_eval", "tools/voice_lab/evaluate_lora.py")
        wav = _make_wav_bytes(0.5)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            models = root / "models"
            en_dir = models / "en_voice"
            ja_dir = models / "ja_voice"
            pl_dir = models / "pl_voice"
            for d, meta_extra in (
                (en_dir, {"language": "english"}),
                (ja_dir, {"language": "japanese"}),
                (pl_dir, {"language": "auto", "dataset_language": "pl"}),
            ):
                write_test_serving_adapter(d)
                meta_path = d / "training_meta.json"
                meta = json.loads(meta_path.read_text(encoding="utf-8"))
                meta.update(meta_extra)
                meta_path.write_text(json.dumps(meta), encoding="utf-8")

            manifest_path = models / "manifest.json"
            manifest_path.write_text(json.dumps([
                {"id": "en_voice", "dataset_id": "en_voice", "language": "english"},
                {"id": "ja_voice", "dataset_id": "ja_voice", "language": "japanese"},
                {"id": "pl_voice", "dataset_id": "pl_voice", "language": "auto", "dataset_language": "pl"},
            ]), encoding="utf-8")
            config_path = root / "config.json"
            config_path.write_text(json.dumps({"tts": {"language": "English"}}), encoding="utf-8")

            engine_calls: list[tuple[str, str]] = []
            engine_configs: list[str] = []

            class FakeEngine:
                def __init__(self, cfg):
                    self._lang = cfg.get("tts", {}).get("language", "English")
                    engine_configs.append(self._lang)

                def get_model_settings(self):
                    return lora_evidence.get_tts_model_settings({"tts": {"language": self._lang}})

                def get_lora_serving_identity(self):
                    return {"device": "cpu", "dtype": "float32", "merge_mode": "merged", "policy_version": 1}

                def generate_voice(self, *, text, output_path, **kwargs):
                    engine_calls.append((self._lang, text))
                    Path(output_path).write_bytes(wav)
                    return True

            class FakeEmbedding:
                def eval(self):
                    return self

                def encode_batch(self, tensor):
                    import torch
                    return torch.ones((1, 1, 8), dtype=torch.float32)

            fake_sb = SimpleNamespace(
                inference=SimpleNamespace(
                    speaker=SimpleNamespace(
                        EncoderClassifier=SimpleNamespace(from_hparams=lambda **kw: FakeEmbedding())
                    )
                )
            )
            argv = [
                "evaluate_lora.py",
                "--manifest", str(manifest_path),
                "--models-dir", str(models),
                "--config", str(config_path),
                "--device", "cpu",
            ]
            with patch.object(sys, "argv", argv), \
                 patch.object(evaluate_lora, "TTSEngine", FakeEngine), \
                 patch.dict(sys.modules, {
                     "speechbrain": fake_sb,
                     "speechbrain.inference": fake_sb.inference,
                     "speechbrain.inference.speaker": fake_sb.inference.speaker,
                 }), \
                 contextlib.redirect_stdout(io.StringIO()):
                rc = evaluate_lora.main()

            self.assertEqual(0, rc)
            # Engine was initialized for English then switched to Japanese; Polish never generated!
            self.assertEqual(["English", "Japanese"], engine_configs)
            self.assertEqual(
                [
                    ("English", vl.PROBES_BY_LANGUAGE["english"][0][1]),
                    ("English", vl.PROBES_BY_LANGUAGE["english"][1][1]),
                    ("Japanese", vl.PROBES_BY_LANGUAGE["japanese"][0][1]),
                    ("Japanese", vl.PROBES_BY_LANGUAGE["japanese"][1][1]),
                ],
                engine_calls,
            )

            en_eval = json.loads((en_dir / "evaluation.json").read_text(encoding="utf-8"))
            ja_eval = json.loads((ja_dir / "evaluation.json").read_text(encoding="utf-8"))
            pl_eval = json.loads((pl_dir / "evaluation.json").read_text(encoding="utf-8"))

            self.assertEqual("pass", en_eval["status"])
            self.assertEqual("english", en_eval["language"])
            self.assertTrue(en_eval["score_comparability"]["comparable_with_prior_english_evaluations"])
            # Exact literal English probe and spec hash parity with pre-change main!
            legacy_en_probes = (
                ("narration", "The ancient library stood quietly beneath a sky filled with stars."),
                ("dialogue", "I understand the danger, but we cannot abandon them now."),
            )
            self.assertEqual(legacy_en_probes, tuple(evaluate_lora.PROBES))
            self.assertEqual(
                "5024272c71d667a433ae1b395e5c0d897c0897bd49657de80e2f6b1384a0b3a0",
                lora_evidence.get_evaluation_spec_sha256(
                    evaluate_lora.PROBES, evaluate_lora.EVALUATION_SEED, evaluate_lora.THRESHOLDS,
                ),
            )
            expected_en_spec = lora_evidence.get_evaluation_spec_sha256(
                legacy_en_probes, evaluate_lora.EVALUATION_SEED, evaluate_lora.THRESHOLDS,
                lora_evidence.get_tts_model_settings({}),
                serving_identity={"device": "cpu", "dtype": "float32", "merge_mode": "merged", "policy_version": 1},
            )
            self.assertEqual(expected_en_spec, en_eval["evidence"]["evaluation_spec_sha256"])

            self.assertEqual("pass", ja_eval["status"])
            self.assertEqual("japanese", ja_eval["language"])
            self.assertEqual("Japanese", ja_eval["synthesis_settings"]["language"])
            self.assertFalse(ja_eval["score_comparability"]["comparable_with_prior_english_evaluations"])

            self.assertEqual("not_tested", pl_eval["status"])
            self.assertEqual("pl", pl_eval["language"])
            self.assertEqual([], pl_eval["probes"])
            self.assertFalse(pl_eval["score_comparability"]["comparable_with_prior_english_evaluations"])

            # Re-running skips all three (including Japanese and not_tested Polish) with zero new generation!
            engine_calls.clear()
            with patch.object(sys, "argv", argv), \
                 patch.object(evaluate_lora, "TTSEngine", FakeEngine), \
                 patch.dict(sys.modules, {
                     "speechbrain": fake_sb,
                     "speechbrain.inference": fake_sb.inference,
                     "speechbrain.inference.speaker": fake_sb.inference.speaker,
                 }), \
                 contextlib.redirect_stdout(io.StringIO()):
                rc2 = evaluate_lora.main()
            self.assertEqual(0, rc2)
            self.assertEqual([], engine_calls)


class VoiceLabAndTrainingRouteAndPageTests(unittest.TestCase):
    def test_voicelab_inspect_preflight_and_commands_enforce_language(self):
        app = FastAPI()
        app.include_router(voicelab_router.router)
        wav = _make_wav_bytes(0.2)
        probe = {
            "deps": {"librosa": True, "peft": True, "speechbrain": True, "llama_cpp": True},
            "gpu": None, "cuda_available": False, "mps_available": False,
        }
        with tempfile.TemporaryDirectory() as tmp, TestClient(app) as client:
            root = Path(tmp)
            deduped = root / "_deduped"
            deduped.mkdir()
            _make_zip(
                deduped / "ja_reader.zip",
                [{"audio_filepath": "train/c.wav", "text": "静かな朝の光が道を照らしていた。", "language": "japanese"}],
                wav,
            )
            _make_zip(
                deduped / "mystery.zip",
                [{"audio_filepath": "train/c.wav", "text": "OK 123."}],
                wav,
            )
            cfg = {"zips_dir": str(root), "rocm_python": sys.executable, "profiler_model": "", "epub_dirs": []}
            with patch.object(voicelab_router, "DATA_DIR", str(root)), \
                 patch.object(voicelab_router, "_load_voicelab_config", return_value=cfg), \
                 patch.object(voicelab_router, "_load_manifest", return_value=[]), \
                 patch.object(voicelab_router, "_probe_voicelab_interpreter", return_value=probe), \
                 patch.object(voicelab_router.shutil, "disk_usage", return_value=SimpleNamespace(free=30 * 1024**3)):
                insp = client.get("/api/voicelab/inspect")
                self.assertEqual(200, insp.status_code, insp.text)
                langs = insp.json()["languages"]
                self.assertEqual({"japanese": 1}, langs["summary"])
                self.assertEqual(["mystery.zip"], [u["dataset"] for u in langs["uncertain"]])

                # Preflight without override MUST block on uncertain dataset.
                pf_blocked = client.post("/api/voicelab/preflight", json={"stages": ["train"], "device": "cpu"})
                self.assertEqual(200, pf_blocked.status_code)
                self.assertFalse(pf_blocked.json()["ready"])
                self.assertIn("language_uncertain", [b["code"] for b in pf_blocked.json()["blockers"]])

                # Preflight WITH explicit language override succeeds and changes preflight_id.
                pf_ok = client.post(
                    "/api/voicelab/preflight",
                    json={"stages": ["train"], "device": "cpu", "language": "japanese"},
                )
                self.assertEqual(200, pf_ok.status_code)
                self.assertTrue(pf_ok.json()["ready"], pf_ok.json())
                self.assertNotEqual(pf_blocked.json()["preflight_id"], pf_ok.json()["preflight_id"])

                # Typo language is rejected with 422.
                pf_bad = client.post(
                    "/api/voicelab/preflight",
                    json={"stages": ["train"], "device": "cpu", "language": "englsh"},
                )
                self.assertEqual(422, pf_bad.status_code)

            # Command builder: default omits --language (per-dataset); override passes --language.
            cmd_default = voicelab_router._voicelab_build_commands(
                voicelab_router.VoiceLabRequest(stages=["train"], device="cpu"), cfg, str(root)
            )[0][1]
            self.assertNotIn("--language", cmd_default)
            cmd_override = voicelab_router._voicelab_build_commands(
                voicelab_router.VoiceLabRequest(stages=["train"], device="cpu", language="german"), cfg, str(root)
            )[0][1]
            self.assertEqual("german", cmd_override[cmd_override.index("--fallback_language") + 1])

    def test_training_tab_routes_expose_dataset_language_and_validate_training_language(self):
        app = FastAPI()
        app.include_router(lora_router.router)
        wav = _make_wav_bytes(0.2)
        with tempfile.TemporaryDirectory() as tmp, TestClient(app) as client:
            datasets_dir = Path(tmp) / "datasets"
            datasets_dir.mkdir()
            ja_zip = _make_zip(
                Path(tmp) / "ja_set.zip",
                [{"audio_filepath": "c.wav", "text": "静かな朝の光が道を照らしていた。", "language": "ja"}],
                wav,
            )
            with patch.object(lora_router, "LORA_DATASETS_DIR", str(datasets_dir)):
                up = client.post(
                    "/api/lora/upload_dataset",
                    files={"file": ("ja_set.zip", ja_zip.read_bytes(), "application/zip")},
                )
                self.assertEqual(200, up.status_code, up.text)
                self.assertEqual("japanese", up.json()["language"])
                self.assertEqual("japanese", up.json()["training_language"])
                self.assertEqual("recorded", up.json()["language_source"])

                listing = client.get("/api/lora/datasets")
                self.assertEqual(200, listing.status_code)
                self.assertEqual("japanese", listing.json()[0]["language"])
                self.assertEqual("japanese", listing.json()[0]["training_language"])

            # LoraTrainingRequest accepts "auto" and rejects typos.
            req_auto = lora_router.LoraTrainingRequest(name="v1", dataset_id="ja_set", language="auto")
            self.assertEqual("auto", req_auto.language)
            with self.assertRaises(ValidationError):
                lora_router.LoraTrainingRequest(name="v1", dataset_id="ja_set", language="englsh")

    def test_real_voicelab_and_training_page_js_show_and_change_language(self):
        voicelab_js = str(STATIC / "js" / "app-voicelab.js")
        training_js = str(STATIC / "js" / "app-training.js")
        script = (
            DOM_FIXTURE
            + """
function t(key, fallback, vars) {
  let out = fallback;
  if (vars) { for (const [k, v] of Object.entries(vars)) { out = out.replaceAll('{' + k + '}', String(v)); } }
  return out;
}
function escapeHtml(s) { return String(s ?? ''); }
function _makePauseResumeHandler() { return () => {}; }
function _resetPauseBtn() {}
function showToast() {}
function showActionError() {}
function describeApiError(e) { return String(e); }
function taskStatusLabel(s) { return s; }
context.t = t;
context.window = context;
context.escapeHtml = escapeHtml;
context._makePauseResumeHandler = _makePauseResumeHandler;
context._resetPauseBtn = _resetPauseBtn;
context.showToast = showToast;
context.showActionError = showActionError;
context.describeApiError = describeApiError;
context.taskStatusLabel = taskStatusLabel;

function addEl(tag, id, attrs = {}) {
  const el = new Element(tag, {id, ...attrs});
  body.appendChild(el);
  return el;
}
const zips = addEl('input', 'vl-zips_dir'); zips.value = '/data/zips';
const inspectEl = addEl('div', 'vl-inspect');
const langSel = addEl('select', 'vl-language'); langSel.value = '';
const langHint = addEl('div', 'vl-language-hint');
const devSel = addEl('select', 'vl-device'); devSel.value = 'cpu';
const tl = addEl('input', 'vl-target-loss'); tl.value = '4.15';
const me = addEl('input', 'vl-max-epochs'); me.value = '6';
const lr = addEl('input', 'vl-lora-r'); lr.value = '64';
const cc = addEl('input', 'vl-candidate-checkpoints'); cc.value = '2';
const na = addEl('input', 'vl-name-apply'); na.checked = true;
const no = addEl('input', 'vl-name-overwrite'); no.checked = false;
const stTrain = addEl('input', 'vl-stage-train', {class: 'vl-stage', type: 'checkbox', value: 'train'}); stTrain.checked = true;
const pfEl = addEl('div', 'vl-preflight');

// Training tab elements
const dsList = addEl('div', 'lora-datasets-list');
const dsSelect = addEl('select', 'lora-dataset-select');
const dsStatus = addEl('div', 'lora-datasets-refresh-status');
const dsRetry = addEl('button', 'lora-datasets-refresh-retry');
const trainLang = addEl('select', 'lora-language'); trainLang.value = 'english';
const trainHint = addEl('div', 'lora-language-hint');

Object.defineProperty(Element.prototype, 'innerHTML', {
  get() { return this._html ?? ''; },
  set(v) { this._html = String(v); },
});

context.API = {
  get: async (url) => {
    if (url.startsWith('/api/voicelab/inspect')) {
      return {
        narrator_count: 2, deduped_exists: true, deduped_count: 2,
        manifest: {trained: 0, evaluated: 0, profiled: 0, unnamed: 0},
        quality: {zip_count: 0, warning_clip_count: 0},
        languages: {
          datasets: [
            {dataset: 'ja.zip', dataset_language: 'japanese', training_language: 'japanese', source: 'recorded'},
            {dataset: 'mystery.zip', dataset_language: null, training_language: null, source: 'uncertain'},
          ],
          summary: {japanese: 1},
          uncertain: [{dataset: 'mystery.zip'}],
        },
      };
    }
    if (url === '/api/lora/datasets') {
      return [
        {dataset_id: 'ja_set', sample_count: 10, language: 'japanese', training_language: 'japanese', language_source: 'recorded'},
        {dataset_id: 'old_set', sample_count: 5, language: null, training_language: null, language_source: 'uncertain'},
      ];
    }
    throw new Error('unexpected GET ' + url);
  },
};

vm.runInContext(fs.readFileSync("""
            + json.dumps(voicelab_js)
            + """, 'utf8'), context);
vm.runInContext(fs.readFileSync("""
            + json.dumps(training_js)
            + """, 'utf8'), context);

(async () => {
  await context.voicelabInspect();
  assert.ok(langHint.textContent.includes('mystery.zip'), 'must prompt for uncertain dataset: ' + langHint.textContent);
  assert.ok(inspectEl.innerHTML.includes('1 need language'), 'inspect badge missing');
  assert.strictEqual(context.getVoicelabRequest().language, undefined);
  langSel.value = 'japanese';
  assert.strictEqual(context.getVoicelabRequest().language, 'japanese');

  await context.loadLoraDatasets();
  dsSelect.value = 'ja_set';
  dsSelect.onchange();
  assert.strictEqual(trainLang.value, 'japanese');
  assert.ok(trainHint.textContent.includes('japanese'));

  dsSelect.value = 'old_set';
  dsSelect.onchange();
  assert.ok(trainHint.textContent.includes('Confirm the language'));
})().catch((e) => { console.error(e); process.exitCode = 1; });
"""
        )
        with tempfile.NamedTemporaryFile("w", suffix=".js", delete=False, encoding="utf-8") as f:
            f.write(script)
            path = f.name
        try:
            proc = subprocess.run(["node", path], capture_output=True, text=True, encoding="utf-8", timeout=20)
        finally:
            Path(path).unlink(missing_ok=True)
        self.assertEqual(0, proc.returncode, proc.stdout + proc.stderr)


if __name__ == "__main__":
    unittest.main()
