"""Shard-safe isolated FastAPI TestClient harness for stateful Hypothesis machines.

This module is test support (not named ``test_*.py``). Every stateful session
redirects all ``core`` and router data-directory path globals into a fresh
temporary folder via an ``ExitStack``, and restores them cleanly on teardown so
adjacent tests in the same CI shard never see modified global state.
"""
from __future__ import annotations

from contextlib import ExitStack
import copy
import json
import logging
import os
from pathlib import Path
import shutil
import sys
import tempfile
from types import FunctionType
from unittest.mock import patch
import wave

_CORE_PATH_ATTRS = (
    "DATA_DIR",
    "CONFIG_PATH",
    "VOICE_CONFIG_PATH",
    "SCRIPT_PATH",
    "AUDIOBOOK_PATH",
    "M4B_PATH",
    "UPLOADS_DIR",
    "SCRIPTS_DIR",
    "CHUNKS_PATH",
    "VOICE_LIBRARY_PATH",
    "CHARACTER_ALIASES_PATH",
    "REPORTS_DIR",
    "API_LOG_DIR",
    "RUN_HISTORY_DIR",
    "EVALUATION_REVIEWS_DIR",
    "DESIGNED_VOICES_DIR",
    "CLONE_VOICES_DIR",
    "LORA_MODELS_DIR",
    "LORA_DATASETS_DIR",
    "DATASET_BUILDER_DIR",
    "PREPARER_OUTPUT_DIR",
    "VOICELAB_CONFIG_PATH",
    "VOICELINES_DIR",
)


def write_tiny_wav(path: Path, frames: int = 800, rate: int = 24000) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(rate)
        wf.writeframes(b"\x00\x01" * frames)


def write_json(path: Path, payload) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def _build_path_overrides(data_dir: Path) -> dict[str, str]:
    root = str(data_dir)
    return {
        "DATA_DIR": root,
        "CONFIG_PATH": os.path.join(root, "config.json"),
        "VOICE_CONFIG_PATH": os.path.join(root, "voice_config.json"),
        "SCRIPT_PATH": os.path.join(root, "annotated_script.json"),
        "AUDIOBOOK_PATH": os.path.join(root, "cloned_audiobook.mp3"),
        "M4B_PATH": os.path.join(root, "audiobook.m4b"),
        "UPLOADS_DIR": os.path.join(root, "uploads"),
        "SCRIPTS_DIR": os.path.join(root, "scripts"),
        "CHUNKS_PATH": os.path.join(root, "chunks.json"),
        "VOICE_LIBRARY_PATH": os.path.join(root, "voice_library.json"),
        "CHARACTER_ALIASES_PATH": os.path.join(root, "character_aliases.json"),
        "REPORTS_DIR": os.path.join(root, "reports"),
        "API_LOG_DIR": os.path.join(root, "logs", "api"),
        "RUN_HISTORY_DIR": os.path.join(root, "run_history"),
        "EVALUATION_REVIEWS_DIR": os.path.join(root, "evaluation_reviews"),
        "DESIGNED_VOICES_DIR": os.path.join(root, "designed_voices"),
        "CLONE_VOICES_DIR": os.path.join(root, "clone_voices"),
        "LORA_MODELS_DIR": os.path.join(root, "lora_models"),
        "LORA_DATASETS_DIR": os.path.join(root, "lora_datasets"),
        "DATASET_BUILDER_DIR": os.path.join(root, "dataset_builder"),
        "PREPARER_OUTPUT_DIR": os.path.join(root, "preparer_output"),
        "VOICELAB_CONFIG_PATH": os.path.join(root, "voicelab_config.json"),
        "VOICELINES_DIR": os.path.join(root, "voicelines"),
    }


def _app_modules(app_dir: str) -> list:
    prefix = app_dir + os.sep
    found = []
    for mod in list(sys.modules.values()):
        try:
            path = getattr(mod, "__file__", None) or ""
        except ImportError:  # a lazy speechbrain module, see hypothesis_profile._unreadable_modules
            path = ""
        if path.startswith(prefix):
            found.append(mod)
    return found


class IsolatedAppSession:
    """Self-contained FastAPI ``TestClient`` wired to a private temporary ``DATA_DIR``."""

    def __init__(self, seed_fn=None):
        import app as app_module
        import core
        from fastapi.testclient import TestClient
        import project
        from routers import editor

        self._stack = ExitStack()
        self._tmp = tempfile.TemporaryDirectory(prefix="aa2-rules-app-")
        self._stack.callback(self._tmp.cleanup)
        self.data_dir = Path(self._tmp.name).resolve()
        self.core = core
        self.app_module = app_module
        self.editor = editor

        # Snapshot in-memory core/editor globals so close() restores the shard cleanly
        self._saved_claims = dict(core._task_claims)
        self._saved_leases = dict(core._gpu_leases)
        self._saved_pubs = dict(core._saved_book_publications)
        self._saved_process_state = {
            name: copy.deepcopy({
                k: v for k, v in state.items()
                if isinstance(v, (bool, int, float, str, list, dict, type(None)))
            })
            for name, state in core.process_state.items()
        }
        with editor._deleted_chunk_receipts_lock:
            self._saved_receipts = copy.deepcopy(editor._deleted_chunk_receipts)
            editor._deleted_chunk_receipts.clear()
        self._saved_log_disable = logging.root.manager.disable
        logging.disable(logging.CRITICAL)
        self._stack.callback(self._restore_runtime_state)

        core._task_claims.clear()
        for handle in list(core._gpu_leases.values()):
            try:
                handle.close()
            except OSError:
                pass
        core._gpu_leases.clear()
        core._saved_book_publications.clear()
        for name, state in core.process_state.items():
            fresh = self._saved_process_state[name]
            state.clear()
            state.update(copy.deepcopy(fresh))
            state["running"] = False
            state["cancel"] = False
            state["paused"] = False
            state["process"] = None
            state["processes"] = []
            state["pid"] = None
            state["status"] = "idle"
            state["error"] = None
            state["logs"] = []

        # Base config pointing to a non-routable local address so nothing touches the network
        llm = {"base_url": "http://127.0.0.1:9/v1", "api_key": "none", "model_name": "synthetic"}
        write_json(self.data_dir / "config.json", {
            "llm": llm,
            "llm_mode": "local",
            "llm_local": llm,
            "tts": {"mode": "local", "parallel_workers": 1},
        })
        (self.data_dir / "scripts").mkdir(exist_ok=True)
        (self.data_dir / "uploads").mkdir(exist_ok=True)
        (self.data_dir / "voicelines").mkdir(exist_ok=True)
        (self.data_dir / "run_history").mkdir(exist_ok=True)

        if seed_fn is not None:
            seed_fn(self.data_dir)

        app_dir = os.path.dirname(os.path.abspath(core.__file__))
        overrides = _build_path_overrides(self.data_dir)
        orig_values = {attr: getattr(core, attr) for attr in _CORE_PATH_ATTRS if hasattr(core, attr)}
        new_paths = {path: overrides[attr] for attr, path in orig_values.items()}
        orig_manager = core.project_manager
        self.manager = project.ProjectManager(str(self.data_dir))

        self._stack.enter_context(patch.dict(os.environ, {
            "ALEXANDRIA_DATA_DIR": str(self.data_dir),
            "GPU_LOCK": str(self.data_dir / "_gpu.lock"),
        }))
        for mod in _app_modules(app_dir):
            mod_vars = vars(mod)
            for attr, orig_val in orig_values.items():
                if attr in mod_vars and mod_vars[attr] == orig_val:
                    self._stack.enter_context(patch.object(mod, attr, overrides[attr]))
            if "project_manager" in mod_vars and mod_vars["project_manager"] is orig_manager:
                self._stack.enter_context(patch.object(mod, "project_manager", self.manager))
            # A default argument keeps its path from import time, e.g. core._script_line_counts(path=SCRIPT_PATH).
            for function in [value for value in mod_vars.values() if isinstance(value, FunctionType)]:
                defaults = function.__defaults__ or ()
                private = tuple(new_paths.get(value, value) if isinstance(value, str) else value for value in defaults)
                if private != defaults:
                    self._stack.enter_context(patch.object(function, "__defaults__", private))

        self.client = TestClient(app_module.app, base_url="http://127.0.0.1:4200")
        self._stack.callback(self.client.close)

    def reset_for_restart(self) -> None:
        """Simulate the app stopping abruptly and restarting against the same on-disk DATA_DIR."""
        import project

        core = self.core
        for claim in list(core._task_claims.values()):
            lease = claim.get("lease") if isinstance(claim, dict) else None
            if lease is not None:
                try:
                    lease.close()
                except OSError:
                    pass
        core._task_claims.clear()
        for handle in list(core._gpu_leases.values()):
            try:
                handle.close()
            except OSError:
                pass
        core._gpu_leases.clear()
        core._saved_book_publications.clear()
        for name, state in core.process_state.items():
            fresh = self._saved_process_state[name]
            state.clear()
            state.update(copy.deepcopy(fresh))
            state["running"] = False
            state["cancel"] = False
            state["paused"] = False
            state["process"] = None
            state["processes"] = []
            state["pid"] = None
            state["status"] = "idle"
            state["error"] = None
            state["logs"] = []
        with self.editor._deleted_chunk_receipts_lock:
            self.editor._deleted_chunk_receipts.clear()
        # Reload ProjectManager from disk and run the app's real startup recovery!
        app_dir = os.path.dirname(os.path.abspath(core.__file__))
        old_mgr = self.manager
        self.manager = project.ProjectManager(str(self.data_dir))
        for mod in _app_modules(app_dir):
            if vars(mod).get("project_manager") is old_mgr:
                mod.project_manager = self.manager
        core.project_manager = self.manager
        self.editor.project_manager = self.manager
        self.app_module._recover_startup_state()

    def _restore_runtime_state(self) -> None:
        core = self.core
        for claim in list(core._task_claims.values()):
            lease = claim.get("lease") if isinstance(claim, dict) else None
            if lease is not None:
                try:
                    lease.close()
                except OSError:
                    pass
        core._task_claims.clear()
        core._task_claims.update(self._saved_claims)
        core._gpu_leases.clear()
        core._gpu_leases.update(self._saved_leases)
        core._saved_book_publications.clear()
        core._saved_book_publications.update(self._saved_pubs)
        for name, saved in self._saved_process_state.items():
            core.process_state[name].clear()
            core.process_state[name].update(saved)
        with self.editor._deleted_chunk_receipts_lock:
            self.editor._deleted_chunk_receipts.clear()
            self.editor._deleted_chunk_receipts.update(self._saved_receipts)
        logging.disable(self._saved_log_disable)

    def close(self) -> None:
        self._stack.close()
