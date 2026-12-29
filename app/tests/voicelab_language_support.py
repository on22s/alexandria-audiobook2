"""A Voice Lab folder with stand-ins for the trainer, the speaker model and the TTS engine (#3857).

Everything that decides a language is the real code: the routes, the dedup stage, the batch trainer,
the start of train_lora.py, the evaluation and the preview.
"""

import asyncio
import contextlib
import importlib.util
import io
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
from unittest.mock import Mock, patch
import zipfile

from fastapi import BackgroundTasks, FastAPI
from fastapi.testclient import TestClient
import numpy as np
import soundfile as sf

import batch_adapter_registration as registration
import core
from dataset_metadata import get_training_metadata
import lora_evidence
from routers import lora as lora_router
from routers import voicelab as voicelab_router
import pursena_lora_catalog
import pursena_lora_promotion
import pursena_lora_review
import pursena_lora_serving
from tests.refactor_patch_helpers import patch_family
import train_lora
from tests import test_voice_dedup_source_cache as dedup_fixture
from tests.test_support import write_test_serving_adapter

ROOT = Path(__file__).resolve().parents[2]
CAN_RESUME = sys.platform in ("linux", "darwin")  # batch_train_lora.py retries interrupted runs only there
SERVING_IDENTITY = {"device": "cpu", "dtype": "float32", "merge_mode": "merged", "policy_version": 1}

ENGLISH = "The old man was tired, and he went back to the house before it was dark."
GERMAN = "Am frühen Morgen war der ruhige Hafen noch im grauen Nebel und wir gingen los."
JAPANESE = "静かな朝の光が石畳の道を照らしていて、だれもまだ起きていなかった。"
POLISH = "To nie jest łatwe zadanie, ponieważ musimy jeszcze bardzo dużo zrobić dzisiaj."
UNCLEAR = "OK 123."


def load_script(name, relative_path):
    spec = importlib.util.spec_from_file_location(name, ROOT / relative_path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def get_wav_bytes(seconds=0.25, level=0.3):
    time = np.arange(int(seconds * 24000), dtype=np.float32) / 24000
    stream = io.BytesIO()
    sf.write(stream, level * np.sin(2 * np.pi * 440 * time), 24000, format="WAV", subtype="PCM_16")
    return stream.getvalue()


WAV = get_wav_bytes()


def get_speaker_model_modules():
    """Return a stand-in for speechbrain in which every take sounds like the same speaker."""
    def encode(_samples):
        import torch
        return torch.ones((1, 1, 8), dtype=torch.float32)

    model = SimpleNamespace(eval=lambda: model, encode_batch=encode)
    speaker = SimpleNamespace(EncoderClassifier=SimpleNamespace(from_hparams=lambda **_options: model))
    inference = SimpleNamespace(speaker=speaker)
    # Newer code names a fixed model revision with FetchConfig.
    fetching = SimpleNamespace(FetchConfig=SimpleNamespace)
    utils = SimpleNamespace(fetching=fetching)
    return {"speechbrain": SimpleNamespace(inference=inference, utils=utils),
            "speechbrain.inference": inference, "speechbrain.inference.speaker": speaker,
            "speechbrain.utils": utils, "speechbrain.utils.fetching": fetching}


def get_rows(*lines):
    """Turn (text, recorded language or None) pairs into metadata rows with one clip each."""
    return [{"audio_filepath": f"train/clip_{index}.wav", "text": text, **({"language": language} if language else {})}
            for index, (text, language) in enumerate(lines)]


def write_dataset_zip(path, rows, *, wrapper="", level=0.3):
    path.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr(f"{wrapper}metadata.jsonl",
                         "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows))
        for index, row in enumerate(rows):
            # Dedup drops exact copies, so every clip differs.
            archive.writestr(wrapper + row["audio_filepath"], get_wav_bytes(0.05 + index / 1000, level))
    return path


class LanguageLab:
    def __init__(self, test, *, setup_language="English"):
        stack = contextlib.ExitStack()
        test.addCleanup(stack.close)
        self.root = Path(stack.enter_context(tempfile.TemporaryDirectory()))
        self.zips, self.models, self.datasets = (self.root / name for name in ("zips", "models", "datasets"))
        for folder in (self.zips, self.models, self.datasets, self.root / "builtin", self.root / "reviews"):
            folder.mkdir()
        self.manifest = self.models / "manifest.json"
        self.config = self.root / "config.json"
        self.set_setup_language(setup_language)
        self.cfg = {"zips_dir": str(self.zips), "rocm_python": sys.executable, "profiler_model": "", "epub_dirs": []}
        self.batch = load_script("vllang_table_batch", "tools/voice_lab/batch_train_lora.py")
        self.evaluation = load_script("vllang_table_evaluate", "tools/voice_lab/evaluate_lora.py")
        self.spoken = []  # (voice, engine language, sentence)
        self.engines = []
        self.output = ""
        self.crash = set()  # dataset ids whose trainer is killed before it saves anything
        probe = {"deps": dict.fromkeys(("librosa", "peft", "speechbrain", "llama_cpp"), True),
                 "gpu": None, "cuda_available": False, "mps_available": False}
        shared = {"LORA_MODELS_DIR": str(self.models), "LORA_MODELS_MANIFEST": str(self.manifest),
                  "LORA_DATASETS_DIR": str(self.datasets), "CONFIG_PATH": str(self.config)}
        for module, values in (
            (core, {"DATA_DIR": str(self.root)}),
            (voicelab_router, {**shared, "DATA_DIR": str(self.root), "_load_voicelab_config": lambda: self.cfg,
                               "_probe_voicelab_interpreter": Mock(return_value=probe)}),
            (lora_router, {**shared, "BUILTIN_LORA_DIR": str(self.root / "builtin"),
                           "EVALUATION_REVIEWS_DIR": str(self.root / "reviews"),
                           "_load_builtin_lora_manifest": lambda: [], "_load_voice_library": lambda: {},
                           "check_global_gpu_lock": Mock(),
                           "project_manager": SimpleNamespace(engine=None, get_engine=self._build_engine)}),
        ):
            for name, value in values.items():
                if module is lora_router:
                    stack.enter_context(patch_family(
                        (lora_router, pursena_lora_catalog, pursena_lora_promotion,
                         pursena_lora_review, pursena_lora_serving), name, value))
                else:
                    stack.enter_context(patch.object(module, name, value))
        stack.enter_context(patch.object(
            voicelab_router.shutil, "disk_usage", return_value=SimpleNamespace(free=100 * 1024**3)))
        app = FastAPI()
        app.include_router(voicelab_router.router)
        app.include_router(lora_router.router)
        self.client = stack.enter_context(TestClient(app))

    def set_setup_language(self, language):
        self.config.write_text(json.dumps({"tts": {"language": language}}), encoding="utf-8")

    def _build_engine(self, config=None):
        lab = self

        class Engine:
            def __init__(self, language):
                self._language = language

            def get_model_settings(self):
                return lora_evidence.get_tts_model_settings({"tts": {"language": self._language}})

            def get_lora_serving_identity(self):
                return dict(SERVING_IDENTITY)

            def ensure_idle_local_models_released(self):
                return True

            def generate_voice(self, *, text, output_path, voice_config, **_kwargs):
                voice, = voice_config.values()
                lab.spoken.append((voice["adapter_id"], self._language, text))
                Path(output_path).write_bytes(WAV)
                return True

        config = config or json.loads(self.config.read_text(encoding="utf-8"))
        engine = Engine(config["tts"]["language"])
        self.engines.append(engine._language)
        return engine

    # ── The page ──
    def inspect(self, *, dedup):
        response = self.client.get("/api/voicelab/inspect", params={"dedup": dedup})
        assert response.status_code == 200, response.text
        return response.json()["languages"]

    def get_preflight(self, **body):
        response = self.client.post("/api/voicelab/preflight", json={"stages": ["train"], "device": "cpu", **body})
        assert response.status_code == 200, response.text
        return response.json()

    def get_voices(self):
        return {row["dataset_id"]: row for row in self.client.get("/api/lora/models").json()}

    # ── The stages ──
    def dedup(self, clusters=None):
        """Run the real dedup stage; ``clusters`` names the same-speaker groups by ZIP index."""
        fixture = dedup_fixture.VoiceDedupSourceCacheTests()
        fixture.setUp()
        try:
            namespace = fixture.ns
            from voice_dataset_merge import merge_voice_datasets
            figure = SimpleNamespace(subplots=Mock(return_value=(Mock(), Mock())), tight_layout=Mock(),
                                     savefig=Mock(), close=Mock())
            namespace.update(merge_voice_datasets=merge_voice_datasets, plt=figure, sns=Mock(),
                             load_wav_from_zip=lambda *_args, **_kwargs: (np.ones(16), 16000),
                             load_cluster_overrides=lambda *_args: {},
                             cluster_voices=lambda *_args: (clusters, []))
            with contextlib.redirect_stdout(io.StringIO()):
                namespace["run_dedup"](namespace["fixture_model"], "cpu", self.zips, fixture.output)
        finally:
            fixture.doCleanups()

    def _train_voice(self, command):
        """Do what train_lora.py does before it loads the model, then save a finished voice."""
        script = next(index for index, part in enumerate(command) if part.endswith("train_lora.py"))
        with patch.object(sys, "argv", command[script:]):
            args = train_lora.parse_args()
        if Path(args.output_dir).name.rsplit("_", 1)[0] in self.crash:
            raise KeyboardInterrupt
        rows, _used_split = get_training_metadata(args.data_dir)
        args = train_lora.get_language_arguments(args, rows)
        write_test_serving_adapter(args.output_dir)
        with patch.object(train_lora, "get_code_lineage", return_value={}):  # would ask git, through Popen
            meta = train_lora.get_training_checkpoint_metadata(
                args, rows, "ref_sample.wav", rows[0]["text"], 1, 4.1, 4.1, 1.0, 0)
        meta["checkpoint_sha256"] = lora_evidence.get_file_sha256(str(Path(args.output_dir, "adapter_model.safetensors")))
        Path(args.output_dir, "training_meta.json").write_text(json.dumps(meta), encoding="utf-8")

    def _start_trainer(self, command, **_kwargs):
        self._train_voice(command)
        return SimpleNamespace(stdout=io.StringIO("[EPOCH] 1/1 avg_loss=4.1000\n[DONE]\n"), returncode=0,
                               wait=lambda timeout=None: 0, poll=lambda: 0, terminate=lambda: None, kill=lambda: None)

    def run_batch(self, *extra, command=None):
        """Run batch_train_lora.py's main() with the page's command, or as someone types it."""
        argv = command[2:] if command else [
            "batch_train_lora.py", "--zips_dir", str(self.zips / "_deduped"), "--datasets_dir", str(self.datasets),
            "--models_dir", str(self.models), "--manifest", str(self.manifest), "--python", sys.executable,
            "--device", "cpu", *extra]
        output = io.StringIO()
        ready = {"errors": [], "datasets": []}
        with patch.object(sys, "argv", argv), \
             patch.object(self.batch, "get_selected_interpreter_preflight", return_value=ready), \
             patch.object(self.batch, "get_batch_output_preflight", return_value=[]), \
             patch.object(self.batch.subprocess, "Popen", side_effect=self._start_trainer), \
             patch.object(self.batch, "start_owned_subprocess", side_effect=self._start_trainer), \
             patch.object(self.batch, "stop_owned_subprocess", return_value=0), \
             contextlib.redirect_stdout(output):
            try:
                code = self.batch.main()
            except KeyboardInterrupt:
                code = "interrupted"
        self.output = output.getvalue()
        return code

    def run_page(self, **body):
        """Run Voice Lab as the page does: the check, then the commands of its stages."""
        report = self.get_preflight(**body)
        if not report["ready"]:
            return report, None
        request = voicelab_router.VoiceLabRequest(**{"stages": ["train"], "device": "cpu", **body})
        code = None
        for stage, command, _cwd, _env in voicelab_router._voicelab_build_commands(request, self.cfg, str(self.zips)):
            if stage == "dedup":
                self.dedup()
            elif stage == "train":
                code = self.run_batch(command=command)
        return report, code

    def train_on_training_tab(self, dataset_id, **body):
        """Start /api/lora/train and let its background task finish."""
        state = core.process_state["lora_training"]
        saved = dict(state)
        tasks = BackgroundTasks()
        try:
            with patch.object(lora_router, "schedule_claimed_background_task",
                              lambda tasks, _name, work: tasks.add_task(work)), \
                 patch.object(lora_router, "run_process", side_effect=lambda command, _task: self._train_voice(command) or 0):
                request = lora_router.LoraTrainingRequest(name=dataset_id, dataset_id=dataset_id, epochs=1, **body)
                result = asyncio.run(lora_router.lora_start_training(request, tasks))
                asyncio.run(tasks())
        finally:
            state.clear()
            state.update(saved)
        return result["adapter_id"]

    def evaluate(self):
        """Run evaluate_lora.py's main(); return each voice's result with what was spoken for it."""
        self.spoken.clear()
        self.engines.clear()
        argv = ["evaluate_lora.py", "--manifest", str(self.manifest), "--models-dir", str(self.models),
                "--config", str(self.config), "--device", "cpu"]
        output = io.StringIO()
        with patch.object(sys, "argv", argv), patch.object(self.evaluation, "TTSEngine", self._build_engine), \
             patch.dict(sys.modules, get_speaker_model_modules()), contextlib.redirect_stdout(output):
            code = self.evaluation.main()
        self.output = output.getvalue()
        assert code == 0, self.output
        results = {}
        for path in self.models.glob("*/evaluation.json"):
            spoken = [(language, text) for voice, language, text in self.spoken if voice == path.parent.name]
            results[path.parent.name] = {**json.loads(path.read_text(encoding="utf-8")), "spoken": spoken}
        return results

    def preview(self, adapter_id):
        """Return (engine language, sentence) of a new preview."""
        self.spoken.clear()
        with patch_family((core, lora_router, pursena_lora_serving), "claim_gpu_task", return_value="claim"), \
             patch_family((lora_router, pursena_lora_serving), "release_gpu_task_claim"):
            response = self.client.post(f"/api/lora/preview/{adapter_id}")
        assert response.status_code == 200, response.text
        return self.spoken[-1][1:] if self.spoken else response.json()["status"]

    # ── What was there before ──
    def get_dataset_id(self, source):
        """Return the dataset id of "narrator/file.zip" after dedup."""
        return self.batch.sanitize(voicelab_router.get_deduped_zip_name(*source.split("/")))

    def add_finished_voice(self, source, **meta):
        """Register a voice trained earlier from a source ZIP."""
        dataset_id = self.get_dataset_id(source)
        folder = self.models / f"{dataset_id}_1"
        write_test_serving_adapter(folder)
        path = folder / "training_meta.json"
        path.write_text(json.dumps({**json.loads(path.read_text(encoding="utf-8")), **meta}), encoding="utf-8")
        rows = json.loads(self.manifest.read_text(encoding="utf-8")) if self.manifest.exists() else []
        self.manifest.write_text(json.dumps(
            [*rows, {"id": folder.name, "name": folder.name, "dataset_id": dataset_id, **meta}]), encoding="utf-8")
        return folder.name

    def add_interrupted_run(self, source, **settings):
        """Leave behind what a training that was stopped before its first checkpoint leaves."""
        dataset_id = self.get_dataset_id(source)
        zip_path = self.zips / "_deduped" / voicelab_router.get_deduped_zip_name(*source.split("/"))
        registration.apply_batch_registration_intent(
            str(self.models), dataset_id, f"{dataset_id}_1", str(zip_path),
            {"lora_r": 64, "lr": 1e-6, "target_loss": 4.15, **settings},
            ownership=registration.BATCH_OWNERSHIP_PROTOCOL)
