"""Tests for Voice Lab & Training language propagation, detection, resume, and evaluation (#3857)."""

import contextlib
import io
import json
import os
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import zipfile

from fastapi import FastAPI
from fastapi.testclient import TestClient
from hypothesis import example, given, strategies as st
from pydantic import ValidationError

import lora_evidence
from routers import lora as lora_router
from routers import voicelab as voicelab_router
import pursena_lora_catalog
from tests.refactor_patch_helpers import patch_family
from voice_dataset_merge import merge_voice_datasets
import voicelab_language as vl
from tests import hypothesis_profile  # noqa: F401  # registers repo Hypothesis profile
from tests.test_support import create_test_symlink_or_skip, write_test_serving_adapter
from tests.voicelab_language_support import get_speaker_model_modules, get_wav_bytes, load_script

ROOT = Path(__file__).resolve().parents[2]


def _make_zip(path: Path, rows: list[dict], wav_bytes: bytes | None = None) -> Path:
    pcm = wav_bytes or get_wav_bytes()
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
        self.assertEqual(set(vl.QWEN_TTS_LANGUAGES), set(vl.PROBES_BY_LANGUAGE))
        sentences = [text for probes in vl.PROBES_BY_LANGUAGE.values() for _name, text in probes]
        self.assertEqual(20, len(set(sentences)))
        for language, probes in vl.PROBES_BY_LANGUAGE.items():
            with self.subTest(language=language):
                self.assertEqual(["narration", "dialogue"], [name for name, _text in probes])
                self.assertEqual(language, vl.detect_language_from_transcripts(text for _name, text in probes).dataset_language)

    @given(
        language=st.sampled_from([*vl.QWEN_TTS_LANGUAGES, "pl", "nl", "ar", "yue"]),
        spelling=st.sampled_from(["{}", " {} ", "{}-XX", "{}_xx"]),
        upper=st.booleans(),
        setup=st.sampled_from([None, "English", "Auto", "Japanese", "german"]),
    )
    @example(language="japanese", spelling="{}-XX", upper=True, setup="English")
    @example(language="pl", spelling="{}", upper=False, setup="English")
    @example(language="english", spelling="{}", upper=False, setup="Auto")
    @example(language="english", spelling="{}", upper=False, setup="Japanese")
    def test_property_a_recorded_language_is_trained_tested_and_previewed(self, language, spelling, upper, setup):
        code = {"chinese": "zh", "english": "en", "french": "fr", "german": "de", "italian": "it", "japanese": "ja",
                "korean": "ko", "portuguese": "pt", "russian": "ru", "spanish": "es"}.get(language, language)
        recorded = spelling.format(code)
        recorded = recorded.upper() if upper else recorded
        dataset = vl.resolve_dataset_language([{"text": "OK.", "language": recorded}])
        token = language if language in vl.QWEN_TTS_LANGUAGES else "auto"
        self.assertEqual(("recorded", language, token),
                         (dataset.source, dataset.dataset_language, dataset.training_language))
        with tempfile.TemporaryDirectory() as folder:
            Path(folder, "training_meta.json").write_text(json.dumps({"language": token, "dataset_language": language}))
            voice = vl.resolve_adapter_language(folder)
        self.assertEqual((language, token), (voice.dataset_language, voice.training_language))
        plan = vl.get_voice_speech_plan({"tts": {"language": setup}} if setup else {}, voice)
        self.assertEqual(vl.PROBES_BY_LANGUAGE.get(language), plan["probes"])
        spoken = "auto" if (setup, language) == ("Auto", "english") else token
        self.assertEqual(spoken, plan["synthesis_settings"]["language"].lower())


class PreparerAndDedupLanguageTests(unittest.TestCase):
    def test_preparer_records_language_in_zip_and_dedup_preserves_it(self):
        preparer = load_script("vllang_preparer", "alexandria_preparer_rocm_compatible.py")
        wav_bytes = get_wav_bytes(0.2)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            temp_dir = root / "dataset_temp"
            temp_dir.mkdir()
            wav1 = temp_dir / "sample_0000.wav"
            wav2 = temp_dir / "sample_0001.wav"
            wav1.write_bytes(wav_bytes)
            wav2.write_bytes(get_wav_bytes(0.25))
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
        batch = load_script("vllang_batch_train", "tools/voice_lab/batch_train_lora.py")
        wav = get_wav_bytes(0.2)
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
        batch = load_script("vllang_batch_uncertain", "tools/voice_lab/batch_train_lora.py")
        wav = get_wav_bytes(0.2)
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


class EvaluateLoraLanguageTests(unittest.TestCase):
    def test_multilingual_and_not_tested_evaluation_and_english_parity(self):
        evaluate_lora = load_script("vllang_eval", "tools/voice_lab/evaluate_lora.py")
        wav = get_wav_bytes(0.5)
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

            argv = [
                "evaluate_lora.py",
                "--manifest", str(manifest_path),
                "--models-dir", str(models),
                "--config", str(config_path),
                "--device", "cpu",
            ]
            with patch.object(sys, "argv", argv), \
                 patch.object(evaluate_lora, "TTSEngine", FakeEngine), \
                 patch.dict(sys.modules, get_speaker_model_modules()), \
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
                 patch.dict(sys.modules, get_speaker_model_modules()), \
                 contextlib.redirect_stdout(io.StringIO()):
                rc2 = evaluate_lora.main()
            self.assertEqual(0, rc2)
            self.assertEqual([], engine_calls)


class VoiceLabAndTrainingRouteAndPageTests(unittest.TestCase):
    def test_voicelab_inspect_preflight_and_commands_enforce_language(self):
        app = FastAPI()
        app.include_router(voicelab_router.router)
        wav = get_wav_bytes(0.2)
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
        wav = get_wav_bytes(0.2)
        with tempfile.TemporaryDirectory() as tmp, TestClient(app) as client:
            datasets_dir = Path(tmp) / "datasets"
            datasets_dir.mkdir()
            ja_zip = _make_zip(
                Path(tmp) / "ja_set.zip",
                [{"audio_filepath": "c.wav", "text": "静かな朝の光が道を照らしていた。", "language": "ja"}],
                wav,
            )
            with patch_family((lora_router, pursena_lora_catalog), "LORA_DATASETS_DIR", str(datasets_dir)):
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


_MALFORMED_JSON_VALUES = st.one_of(
    st.none(),
    st.booleans(),
    st.integers(-10, 10),
    st.text(max_size=12),
    st.lists(st.text(max_size=6), max_size=3),
    st.dictionaries(st.text(max_size=4), st.text(max_size=4), max_size=2),
)


class VoiceLabLanguageSafetyTests(unittest.TestCase):
    """Issue #4104: malformed metadata shapes, deep JSON recursion parity, bounded reads, and symlink safety."""

    @given(
        output_audio=_MALFORMED_JSON_VALUES,
        audio_filepath=_MALFORMED_JSON_VALUES,
        source_zip=_MALFORMED_JSON_VALUES,
        text=_MALFORMED_JSON_VALUES,
        language=_MALFORMED_JSON_VALUES,
    )
    @example(output_audio=["x"], audio_filepath="train/a.wav", source_zip="n/a.zip", text="Hello there.", language="en")
    @example(output_audio="train/a.wav", audio_filepath=["x"], source_zip="n/a.zip", text="Hello there.", language="en")
    @example(output_audio={"k": "v"}, audio_filepath={"k": "v"}, source_zip="n/a.zip", text="Hello there.", language="en")
    @example(output_audio=None, audio_filepath=None, source_zip="n/a.zip", text="Hello there.", language="en")
    @example(output_audio=123, audio_filepath=True, source_zip="n/a.zip", text="Hello there.", language="en")
    @example(output_audio="train/a.wav", audio_filepath="train/a.wav", source_zip=["x"], text="Hello there.", language="en")
    @example(output_audio="train/a.wav", audio_filepath="train/a.wav", source_zip=123, text="Hello there.", language="en")
    def test_property_merged_metadata_never_crashes_on_arbitrary_json_values(
        self, output_audio, audio_filepath, source_zip, text, language
    ):
        manifest = {
            "sources": [{"path": "narrator/vol1.zip"}, {"path": output_audio}, "not-a-dict"],
            "provenance": [
                {"output_audio": output_audio, "source_zip": source_zip},
                "not-a-dict",
            ],
        }
        rows = [{"audio_filepath": audio_filepath, "text": text, "language": language}]
        result = vl._resolve_merged(rows, manifest, {}, None, None)
        self.assertIsInstance(result, vl.DatasetLanguageResolution)
        labels = vl._get_merged_sources(manifest)
        self.assertIsInstance(labels, list)
        self.assertTrue(all(isinstance(item, str) and item.strip() and item.strip("/\\") for item in labels))

    def test_merged_zip_with_unhashable_and_non_string_paths_does_not_crash(self):
        english_line = "The old man walked slowly along the quiet road before the rain started."
        cases = (
            ("output_audio_list", "train/a.wav", ["x"]),
            ("output_audio_dict", "train/a.wav", {"bad": 1}),
            ("output_audio_int", "train/a.wav", 123),
            ("output_audio_bool", "train/a.wav", True),
            ("output_audio_none", "train/a.wav", None),
            ("audio_filepath_list", ["x"], "train/a.wav"),
            ("audio_filepath_dict", {"bad": 1}, "train/a.wav"),
            ("audio_filepath_int", 123, "train/a.wav"),
            ("audio_filepath_bool", True, "train/a.wav"),
            ("audio_filepath_none", None, "train/a.wav"),
        )
        with tempfile.TemporaryDirectory() as tmp:
            for name, audio_filepath, output_audio in cases:
                with self.subTest(case=name):
                    archive = Path(tmp) / f"{name}.zip"
                    with zipfile.ZipFile(archive, "w") as zf:
                        zf.writestr(
                            "metadata.jsonl",
                            json.dumps({"audio_filepath": audio_filepath, "text": english_line}) + "\n"
                            + "[1, 2, 3]\n"
                            + '"scalar"\n',
                        )
                        zf.writestr(
                            "merge_manifest.json",
                            json.dumps({
                                "sources": [{"path": "reader/vol1.zip"}],
                                "provenance": [
                                    {"output_audio": output_audio, "source_zip": "reader/vol1.zip"},
                                    {"source_zip": "reader/dup.zip", "duplicate_of": "train/a.wav"},
                                ],
                            }),
                        )
                    res = vl.resolve_dataset_language(archive)
                    self.assertEqual("detected", res.source)
                    self.assertEqual("english", res.training_language)

    def test_duplicate_provenance_without_output_audio_never_matches_missing_filepath(self):
        german = "Am frühen Morgen war der ruhige Hafen noch im grauen Nebel und wir gingen los."
        with tempfile.TemporaryDirectory() as tmp:
            archive = Path(tmp) / "dup_none.zip"
            with zipfile.ZipFile(archive, "w") as zf:
                zf.writestr(
                    "metadata.jsonl",
                    json.dumps({"text": german, "language": "de"}) + "\n",
                )
                zf.writestr(
                    "merge_manifest.json",
                    json.dumps({
                        "sources": [{"path": "reader/dup.zip"}],
                        "provenance": [{"source_zip": "reader/dup.zip", "duplicate_of": "train/a.wav"}],
                    }),
                )
            # Choice is for reader/dup.zip, but the row has no audio_filepath so it must NOT match None.
            res = vl.resolve_dataset_language(archive, choices={"reader/dup.zip": "japanese"})
            self.assertEqual("recorded", res.source)
            self.assertEqual("german", res.training_language)

            # Empty output_audio must never match an empty audio_filepath.
            empty_audio = Path(tmp) / "empty_audio.zip"
            with zipfile.ZipFile(empty_audio, "w") as zf:
                zf.writestr(
                    "metadata.jsonl",
                    json.dumps({"audio_filepath": "", "text": german, "language": "de"}) + "\n",
                )
                zf.writestr(
                    "merge_manifest.json",
                    json.dumps({
                        "sources": [{"path": "reader/dup.zip"}],
                        "provenance": [{"output_audio": "", "source_zip": "reader/dup.zip"}],
                    }),
                )
            empty_res = vl.resolve_dataset_language(empty_audio, choices={"reader/dup.zip": "japanese"})
            self.assertEqual(("recorded", "german"), (empty_res.source, empty_res.training_language))

            # Whitespace-only or root-only source_zip must not create a phantom group.
            for bad_label in ("   ", "/", "\\", "///", r"C:\\"):
                with self.subTest(bad_source_zip=bad_label):
                    ws_source = Path(tmp) / f"bad_src_{abs(hash(bad_label))}.zip"
                    with zipfile.ZipFile(ws_source, "w") as zf:
                        zf.writestr(
                            "metadata.jsonl",
                            json.dumps({"audio_filepath": "train/a.wav", "text": german, "language": "de"}) + "\n",
                        )
                        zf.writestr(
                            "merge_manifest.json",
                            json.dumps({
                                "sources": [{"path": "reader/vol1.zip"}],
                                "provenance": [{"output_audio": "train/a.wav", "source_zip": bad_label}],
                            }),
                        )
                    ws_res = vl.resolve_dataset_language(ws_source, choices={bad_label: "japanese"})
                    self.assertEqual(("recorded", "german"), (ws_res.source, ws_res.training_language))

            # Bare root or separator paths in manifest sources must be rejected cleanly.
            self.assertEqual(
                ["reader/vol1.zip"],
                vl._get_merged_sources({
                    "sources": [
                        {"path": "/"},
                        {"path": "\\"},
                        {"path": "///"},
                        {"path": "   "},
                        {"path": "."},
                        {"path": r"C:\\"},
                        {"path": "/srv/zips/reader/vol1.zip"},
                    ]
                }),
            )

    def test_deep_nested_json_handled_consistently_without_recursion_error(self):
        deep_array = "[" * 1500 + "0" + "]" * 1500
        deep_object = '{"a":' * 1500 + "1" + "}" * 1500
        german = "Am frühen Morgen war der ruhige Hafen noch im grauen Nebel und wir gingen los."
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            # 1. Deep training_meta.json returns default English or manifest fallback.
            for idx, payload in enumerate((deep_array, deep_object)):
                adapter = root / f"adapter_{idx}"
                adapter.mkdir()
                (adapter / "training_meta.json").write_text(payload, encoding="utf-8")
                voice = vl.resolve_adapter_language(adapter)
                self.assertEqual(("english", "english", "trained"),
                                 (voice.dataset_language, voice.training_language, voice.source))
                fallback_voice = vl.resolve_adapter_language(adapter, {"language": "korean"})
                self.assertEqual(("korean", "korean", "trained"),
                                 (fallback_voice.dataset_language, fallback_voice.training_language, fallback_voice.source))

            # 2. Deep metadata.jsonl fails loudly with ValueError on both Python 3.10 and 3.14,
            #    including dicts that carry valid top-level fields alongside deep nesting.
            deep_row = (
                '{"text": "' + german + '", "language": "de", "extra": '
                + "[" * 1500 + "0" + "]" * 1500 + "}"
            )
            for idx, payload in enumerate((deep_array, deep_object, deep_row)):
                z_deep = root / f"deep_meta_{idx}.zip"
                with zipfile.ZipFile(z_deep, "w") as zf:
                    zf.writestr("metadata.jsonl", payload + "\n")
                with self.assertRaisesRegex(ValueError, "nesting limit"):
                    vl.resolve_dataset_language(z_deep)

                # Deep conflicting row alongside a valid row must not be silently dropped.
                z_mixed = root / f"deep_meta_mixed_{idx}.zip"
                with zipfile.ZipFile(z_mixed, "w") as zf:
                    zf.writestr(
                        "metadata.jsonl",
                        json.dumps({"audio_filepath": "a.wav", "text": german, "language": "de"}) + "\n"
                        + payload + "\n",
                    )
                with self.assertRaisesRegex(ValueError, "nesting limit"):
                    vl.resolve_dataset_language(z_mixed)

            # Brackets and escaped quotes/backslashes inside JSON strings do not miscount nesting depth.
            bracket_str = '\\"' + "[" * 300 + "]" * 300
            z_str = root / "brackets_in_string.zip"
            with zipfile.ZipFile(z_str, "w") as zf:
                zf.writestr(
                    "metadata.jsonl",
                    json.dumps({"text": bracket_str, "language": "de"}) + "\n",
                )
            self.assertEqual("german", vl.resolve_dataset_language(z_str).training_language)

            # Escaped backslash before closing quote still ends the string so subsequent deep nesting is caught.
            escaped_bs_deep = (
                '{"text": "\\\\", "language": "de", "extra": '
                + "[" * (vl.MAX_JSON_DEPTH + 1) + "0" + "]" * (vl.MAX_JSON_DEPTH + 1) + "}"
            )
            with self.assertRaisesRegex(ValueError, "nesting limit"):
                vl._parse_jsonl_bytes((escaped_bs_deep + "\n").encode("utf-8"))

            # Exact nesting boundary: MAX_JSON_DEPTH succeeds (even when total bracket count exceeds MAX_JSON_DEPTH
            # so the scanner runs), while MAX_JSON_DEPTH + 1 is rejected.
            exact_depth = (
                '{"pad": [], "language": "de", "extra": '
                + "[" * (vl.MAX_JSON_DEPTH - 1) + "0" + "]" * (vl.MAX_JSON_DEPTH - 1) + "}"
            )
            self.assertEqual(1, len(vl._parse_jsonl_bytes((exact_depth + "\n").encode("utf-8"))))
            over_depth = '{"language": "de", "extra": ' + "[" * vl.MAX_JSON_DEPTH + "0" + "]" * vl.MAX_JSON_DEPTH + "}"
            with self.assertRaisesRegex(ValueError, "nesting limit"):
                vl._parse_jsonl_bytes((over_depth + "\n").encode("utf-8"))

            # 3. Deep merge_manifest.json falls back to non-merged resolution cleanly on both runtimes.
            deep_manifest_with_top = (
                '{"sources":[{"path":"reader/vol1.zip"}],'
                '"provenance":[{"output_audio":"a.wav","source_zip":"reader/vol1.zip"}],'
                '"extra":' + "[" * 1500 + "0" + "]" * 1500 + "}"
            )
            for idx, payload in enumerate((deep_array, deep_object, deep_manifest_with_top)):
                z_mm = root / f"deep_manifest_{idx}.zip"
                with zipfile.ZipFile(z_mm, "w") as zf:
                    zf.writestr("metadata.jsonl", json.dumps({"audio_filepath": "a.wav", "text": german, "language": "de"}) + "\n")
                    zf.writestr("merge_manifest.json", payload)
                res_mm = vl.resolve_dataset_language(z_mm)
                self.assertEqual(("recorded", "german"), (res_mm.source, res_mm.training_language))
                self.assertEqual([], vl.get_merged_source_labels(z_mm))

            # Deep training_meta.json with a valid top-level language also falls back identically.
            deep_adapter_top = root / "adapter_deep_top"
            deep_adapter_top.mkdir()
            (deep_adapter_top / "training_meta.json").write_text(
                '{"language":"japanese","extra":' + "[" * 1500 + "0" + "]" * 1500 + "}",
                encoding="utf-8",
            )
            self.assertEqual("english", vl.resolve_adapter_language(deep_adapter_top).training_language)

            # 4. Simulate RecursionError directly so Python 3.14 exercises the except clause too.
            adapter_sim = root / "adapter_sim"
            adapter_sim.mkdir()
            (adapter_sim / "training_meta.json").write_text('{"language": "japanese"}', encoding="utf-8")
            with patch.object(vl.json, "loads", side_effect=RecursionError("simulated depth")):
                voice_sim = vl.resolve_adapter_language(adapter_sim, {"language": "french"})
                self.assertEqual(("french", "french", "trained"),
                                 (voice_sim.dataset_language, voice_sim.training_language, voice_sim.source))
                with self.assertRaisesRegex(ValueError, "nesting limit"):
                    vl._parse_jsonl_bytes(b'{"text": "hi"}\n')

    def test_oversized_zip_members_and_files_are_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            # Compressed bomb exceeding MAX_DATASET_METADATA_BYTES for metadata.jsonl.
            bomb_meta = root / "bomb_meta.zip"
            with zipfile.ZipFile(bomb_meta, "w", zipfile.ZIP_DEFLATED) as zf:
                zf.writestr("metadata.jsonl", b" " * (vl.MAX_DATASET_METADATA_BYTES + 1))
            with self.assertRaisesRegex(ValueError, "limit"):
                vl.resolve_dataset_language(bomb_meta)

            # Compressed bomb exceeding MAX_DATASET_METADATA_BYTES for merge_manifest.json
            # must be rejected (not silently swallowed as empty manifest).
            bomb_manifest = root / "bomb_manifest.zip"
            with zipfile.ZipFile(bomb_manifest, "w", zipfile.ZIP_DEFLATED) as zf:
                zf.writestr("metadata.jsonl", json.dumps({"text": "OK.", "language": "en"}) + "\n")
                zf.writestr("merge_manifest.json", b" " * (vl.MAX_DATASET_METADATA_BYTES + 1))
            with self.assertRaisesRegex(ValueError, "limit"):
                vl.resolve_dataset_language(bomb_manifest)

            # Stream overrun (declared file_size lies as small, stream yields > cap)
            # is capped at max_bytes + 1 bytes and rejected.
            spoofed = root / "spoofed.zip"
            with zipfile.ZipFile(spoofed, "w", zipfile.ZIP_DEFLATED) as zf:
                zf.writestr("metadata.jsonl", b"{}\n")
            read_sizes: list[int] = []

            class LyingStream(io.BytesIO):
                def read(self, size=-1):
                    read_sizes.append(size)
                    return super().read(size)

            with patch.object(vl, "MAX_DATASET_METADATA_BYTES", 1024), \
                 patch.object(zipfile.ZipFile, "open", return_value=LyingStream(b" " * 4096)):
                with self.assertRaisesRegex(ValueError, "limit"):
                    vl.resolve_dataset_language(spoofed)
            self.assertEqual([1025], read_sizes)

            # Exact-boundary valid metadata (size == limit) still succeeds for ZIP, directory, and adapter.
            exact_line = (json.dumps({"text": "OK.", "language": "de"}) + "\n").encode("utf-8")
            exact_zip = root / "exact.zip"
            with zipfile.ZipFile(exact_zip, "w", zipfile.ZIP_DEFLATED) as zf:
                zf.writestr("metadata.jsonl", exact_line)
            with patch.object(vl, "MAX_DATASET_METADATA_BYTES", len(exact_line)):
                self.assertEqual("german", vl.resolve_dataset_language(exact_zip).training_language)

            # Directory metadata file exceeding byte cap is rejected; exact limit passes.
            big_dir = root / "big_dir"
            big_dir.mkdir()
            (big_dir / "metadata.jsonl").write_bytes(exact_line)
            with patch.object(vl, "MAX_DATASET_METADATA_BYTES", len(exact_line)):
                self.assertEqual("german", vl.resolve_dataset_language(big_dir).training_language)
            with patch.object(vl, "MAX_DATASET_METADATA_BYTES", len(exact_line) - 1):
                with self.assertRaisesRegex(ValueError, "limit"):
                    vl.resolve_dataset_language(big_dir)

            # Oversized training_meta.json falls back cleanly; exact limit loads.
            exact_meta = json.dumps({"language": "japanese"}).encode("utf-8")
            big_adapter = root / "big_adapter"
            big_adapter.mkdir()
            (big_adapter / "training_meta.json").write_bytes(exact_meta)
            with patch.object(vl, "MAX_TRAINING_META_BYTES", len(exact_meta)):
                self.assertEqual("japanese", vl.resolve_adapter_language(big_adapter).training_language)
            with patch.object(vl, "MAX_TRAINING_META_BYTES", len(exact_meta) - 1):
                voice = vl.resolve_adapter_language(big_adapter, {"language": "german"})
                self.assertEqual(("german", "german", "trained"),
                                 (voice.dataset_language, voice.training_language, voice.source))

            # File growing past max_bytes after fstat is still capped at max_bytes + 1 and rejected.
            grow_dir = root / "grow_dir"
            grow_dir.mkdir()
            grow_file = grow_dir / "metadata.jsonl"
            grow_file.write_bytes(b" " * 10)
            orig_fstat = os.fstat

            class _ShrunkStat:
                def __init__(self, real):
                    self._real = real

                @property
                def st_mode(self):
                    return self._real.st_mode

                @property
                def st_size(self):
                    return 2

            with patch.object(vl.os, "fstat", side_effect=lambda fd: _ShrunkStat(orig_fstat(fd))):
                with self.assertRaisesRegex(ValueError, "limit"):
                    vl._read_bounded_file(grow_file, 4)

    def test_zip_symlink_member_is_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            for label, mode in (
                ("symlink", 0o120777),
                ("fifo", 0o010644),
                ("dir", 0o040755),
                ("chr", 0o020644),
            ):
                with self.subTest(member_type=label):
                    archive = Path(tmp) / f"{label}_member.zip"
                    with zipfile.ZipFile(archive, "w") as zf:
                        info = zipfile.ZipInfo("metadata.jsonl")
                        info.external_attr = (mode << 16)
                        zf.writestr(info, "/etc/passwd")
                    with self.assertRaisesRegex(ValueError, "regular file"):
                        vl.resolve_dataset_language(archive)

    def test_invalid_utf8_and_utf8_bom_handling(self):
        german = "Am frühen Morgen war der ruhige Hafen noch im grauen Nebel und wir gingen los."
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            # Invalid UTF-8 metadata.jsonl raises ValueError cleanly.
            bad_utf8 = root / "bad_utf8.zip"
            with zipfile.ZipFile(bad_utf8, "w") as zf:
                zf.writestr("metadata.jsonl", b"\xff\xfe\x80\n")
            with self.assertRaises(ValueError) as ctx:
                vl.resolve_dataset_language(bad_utf8)
            self.assertIs(type(ctx.exception), ValueError)

            # Invalid UTF-8 merge_manifest.json degrades cleanly to non-merged.
            bad_mm = root / "bad_mm.zip"
            with zipfile.ZipFile(bad_mm, "w") as zf:
                zf.writestr("metadata.jsonl", json.dumps({"text": german, "language": "de"}) + "\n")
                zf.writestr("merge_manifest.json", b"\xff\xfe\x80")
            res = vl.resolve_dataset_language(bad_mm)
            self.assertEqual(("recorded", "german"), (res.source, res.training_language))

            # Invalid UTF-8 training_meta.json degrades cleanly to fallback / English.
            bad_adapter = root / "bad_adapter"
            bad_adapter.mkdir()
            (bad_adapter / "training_meta.json").write_bytes(b"\xff\xfe\x80")
            self.assertEqual("english", vl.resolve_adapter_language(bad_adapter).training_language)

            # Valid UTF-8 BOM metadata.jsonl, merge_manifest.json, and training_meta.json all load cleanly.
            bom_zip = root / "bom.zip"
            with zipfile.ZipFile(bom_zip, "w") as zf:
                zf.writestr(
                    "metadata.jsonl",
                    b"\xef\xbb\xbf" + (json.dumps({"audio_filepath": "train/a.wav", "text": german, "language": "de"}) + "\n").encode("utf-8"),
                )
                zf.writestr(
                    "merge_manifest.json",
                    b"\xef\xbb\xbf" + json.dumps({
                        "sources": [{"path": "reader/vol1.zip"}],
                        "provenance": [{"output_audio": "train/a.wav", "source_zip": "reader/vol1.zip"}],
                    }).encode("utf-8"),
                )
            bom_res = vl.resolve_dataset_language(bom_zip)
            self.assertEqual(("recorded", "german"), (bom_res.source, bom_res.training_language))
            self.assertEqual(["reader/vol1.zip"], vl.get_merged_source_labels(bom_zip))

            bom_adapter = root / "bom_adapter"
            bom_adapter.mkdir()
            (bom_adapter / "training_meta.json").write_bytes(
                b"\xef\xbb\xbf" + json.dumps({"language": "japanese"}).encode("utf-8")
            )
            self.assertEqual("japanese", vl.resolve_adapter_language(bom_adapter).training_language)

    def test_symlinked_datasets_metadata_and_adapters_are_refused(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            outside_meta = root / "outside_metadata.jsonl"
            outside_meta.write_text(json.dumps({"text": "OK.", "language": "ja"}) + "\n", encoding="utf-8")
            outside_zip = _make_zip(root / "outside.zip", [{"audio_filepath": "a.wav", "text": "OK.", "language": "ja"}])
            outside_dir = root / "outside_dir"
            outside_dir.mkdir()
            (outside_dir / "metadata.jsonl").write_text(json.dumps({"text": "OK.", "language": "ja"}) + "\n", encoding="utf-8")
            outside_adapter = root / "outside_adapter"
            outside_adapter.mkdir()
            (outside_adapter / "training_meta.json").write_text(json.dumps({"language": "japanese"}), encoding="utf-8")

            # 1. Symlinked ZIP file is refused.
            link_zip = root / "link.zip"
            create_test_symlink_or_skip(link_zip, outside_zip)
            with self.assertRaisesRegex(ValueError, "symlink"):
                vl.resolve_dataset_language(link_zip)

            # 2. Symlinked dataset directory is refused.
            link_dir = root / "link_dir"
            create_test_symlink_or_skip(link_dir, outside_dir, target_is_directory=True)
            with self.assertRaisesRegex(ValueError, "symlink"):
                vl.resolve_dataset_language(link_dir)

            # 3. Symlinked metadata.jsonl inside a real dataset directory is refused.
            ds_meta_link = root / "ds_meta_link"
            ds_meta_link.mkdir()
            create_test_symlink_or_skip(ds_meta_link / "metadata.jsonl", outside_meta)
            with self.assertRaisesRegex(ValueError, "symlink"):
                vl.resolve_dataset_language(ds_meta_link)

            # 4. Symlinked train/ subdirectory inside a real dataset directory is refused.
            ds_train_link = root / "ds_train_link"
            ds_train_link.mkdir()
            create_test_symlink_or_skip(ds_train_link / "train", outside_dir, target_is_directory=True)
            with self.assertRaisesRegex(ValueError, "symlink"):
                vl.resolve_dataset_language(ds_train_link)

            # 5. Symlinked training_meta.json and symlinked adapter_dir are ignored (never read target).
            adapter_meta_link = root / "adapter_meta_link"
            adapter_meta_link.mkdir()
            create_test_symlink_or_skip(adapter_meta_link / "training_meta.json", outside_adapter / "training_meta.json")
            self.assertEqual("english", vl.resolve_adapter_language(adapter_meta_link).training_language)

            adapter_dir_link = root / "adapter_dir_link"
            create_test_symlink_or_skip(adapter_dir_link, outside_adapter, target_is_directory=True)
            self.assertEqual("english", vl.resolve_adapter_language(adapter_dir_link).training_language)

            # 6. Dangling symlink metadata files are refused rather than silently ignored.
            ds_dangling = root / "ds_dangling"
            ds_dangling.mkdir()
            create_test_symlink_or_skip(ds_dangling / "metadata.jsonl", root / "missing_target.jsonl")
            with self.assertRaisesRegex(ValueError, "symlink"):
                vl.resolve_dataset_language(ds_dangling)

            # 7. Defense-in-depth inside _open_regular_file: O_NOFOLLOW, O_NONBLOCK, ELOOP, and S_ISREG.
            regular_file = root / "regular.txt"
            regular_file.write_bytes(b"ok")
            seen_flags: list[int] = []
            real_open = os.open

            def spy_open(target, flags):
                seen_flags.append(flags)
                return real_open(target, flags)

            with patch.object(vl.os, "open", side_effect=spy_open):
                with vl._open_regular_file(regular_file) as handle:
                    self.assertEqual(b"ok", handle.read())
            if hasattr(os, "O_NOFOLLOW"):
                self.assertTrue(seen_flags[-1] & os.O_NOFOLLOW)
            if hasattr(os, "O_NONBLOCK"):
                self.assertTrue(seen_flags[-1] & os.O_NONBLOCK)

            with patch.object(vl, "is_link_or_junction", return_value=False):
                with patch.object(vl.os, "open", side_effect=OSError(vl.errno.ELOOP, "loop")):
                    with self.assertRaisesRegex(ValueError, "symlink"):
                        vl.resolve_dataset_language(link_zip)

            class _FifoStat:
                st_mode = vl.stat.S_IFIFO | 0o644
                st_size = 0

            with patch.object(vl.os, "fstat", side_effect=lambda _fd: _FifoStat()):
                with self.assertRaisesRegex(ValueError, "regular file"):
                    vl._open_regular_file(regular_file)

    def test_validate_dataset_language_choices_rejects_non_mapping(self):
        with self.assertRaises(ValueError):
            vl.validate_dataset_language_choices(["not", "a", "mapping"])


if __name__ == "__main__":
    unittest.main()
