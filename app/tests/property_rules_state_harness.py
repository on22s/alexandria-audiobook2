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
    "LORA_MODELS_MANIFEST",
    "LORA_DATASETS_DIR",
    "DATASET_BUILDER_DIR",
    "PREPARER_OUTPUT_DIR",
    "VOICELAB_CONFIG_PATH",
    "VOICELINES_DIR",
)

# Relative runtime paths under DATA_DIR that modules outside core bind directly.
_EXTRA_DATA_REL_PATHS = (
    ("designed_voices", "manifest.json"),
    ("clone_voices", "manifest.json"),
    ("lora_models", "manifest.json"),
    ("casting_marks.json",),
    ("reports", "benchmarks", "environment_baselines.json"),
    ("state.json",),
    ("logs", "llm_responses.log"),
    ("logs", "llm_responses.requests.log"),
)

# Read-only repository-root constants (not runtime user data) that legitimately live under ROOT_DIR.
_READONLY_REPO_ATTRS = frozenset({
    "ROOT_DIR",
    "REPO",
    "_REPO_ROOT",
    "BUILTIN_LORA_DIR",
    "PREPARER_SCRIPT_PATH",
    "PREPARER_ENV_PYTHON",
    "GPU_JOB",
    "_PROMPTS_FILE",
    "DEFAULT_PATH",
})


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
        "LORA_MODELS_MANIFEST": os.path.join(root, "lora_models", "manifest.json"),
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
        if mod is None:
            continue
        mod_dict = object.__getattribute__(mod, "__dict__") if hasattr(mod, "__dict__") else None
        path = mod_dict.get("__file__") if isinstance(mod_dict, dict) else None
        if isinstance(path, str) and path.startswith(prefix):
            found.append(mod)
    return found


def _remap_path_value(value, new_paths: dict[str, str]):
    if isinstance(value, str):
        return new_paths.get(os.path.normcase(os.path.abspath(value)), value) if os.path.isabs(value) else value
    if isinstance(value, Path):
        if not value.is_absolute():
            return value
        mapped = new_paths.get(os.path.normcase(os.path.abspath(str(value))))
        return Path(mapped) if mapped is not None else value
    return value


def _iter_module_functions(mod_vars: dict) -> list[FunctionType]:
    funcs: list[FunctionType] = []
    for value in mod_vars.values():
        if isinstance(value, FunctionType):
            funcs.append(value)
        elif isinstance(value, type):
            for member in vars(value).values():
                if isinstance(member, FunctionType):
                    funcs.append(member)
    return funcs


def _snapshot_watched_paths(paths: list[str]) -> dict[str, tuple[bool, int | None, int | None]]:
    snap: dict[str, tuple[bool, int | None, int | None]] = {}
    for p in paths:
        try:
            st_info = os.lstat(p)
            snap[p] = (True, st_info.st_size, st_info.st_mtime_ns)
        except OSError:
            snap[p] = (False, None, None)
    return snap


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
        orig_data_dir = os.path.normcase(os.path.abspath(orig_values["DATA_DIR"]))
        new_paths = {os.path.normcase(os.path.abspath(path)): overrides[attr] for attr, path in orig_values.items()}
        for parts in _EXTRA_DATA_REL_PATHS:
            new_paths.setdefault(
                os.path.normcase(os.path.abspath(os.path.join(orig_data_dir, *parts))),
                os.path.join(str(self.data_dir), *parts),
            )
        orig_manager = core.project_manager
        self.manager = project.ProjectManager(str(self.data_dir))

        self._watched_orig_paths = sorted(set(new_paths.keys()) - {orig_data_dir})
        self._watched_before = _snapshot_watched_paths(self._watched_orig_paths)

        self._stack.enter_context(patch.dict(os.environ, {
            "ALEXANDRIA_DATA_DIR": str(self.data_dir),
            "GPU_LOCK": str(self.data_dir / "_gpu.lock"),
        }))
        tests_prefix = os.path.join(app_dir, "tests") + os.sep
        for mod in _app_modules(app_dir):
            mod_file = mod.__dict__.get("__file__", "")
            if mod_file.startswith(tests_prefix):
                continue
            mod_vars = vars(mod)
            for attr, val in list(mod_vars.items()):
                if attr in _READONLY_REPO_ATTRS:
                    continue
                if attr in orig_values and val == orig_values[attr]:
                    self._stack.enter_context(patch.object(mod, attr, overrides[attr]))
                elif isinstance(val, (str, Path)) and os.path.isabs(str(val)):
                    mapped = _remap_path_value(val, new_paths)
                    if mapped != val:
                        self._stack.enter_context(patch.object(mod, attr, mapped))
            if "project_manager" in mod_vars and mod_vars["project_manager"] is orig_manager:
                self._stack.enter_context(patch.object(mod, "project_manager", self.manager))
            if mod.__name__ == "generate_script" and "get_response_log_path" in mod_vars:
                self._stack.enter_context(patch.object(
                    mod,
                    "get_response_log_path",
                    side_effect=lambda filename="llm_responses.log": str(self.data_dir / "logs" / filename),
                ))
            # A default argument keeps its path from import time, e.g. core._script_line_counts(path=SCRIPT_PATH).
            for function in _iter_module_functions(mod_vars):
                defaults = function.__defaults__ or ()
                private = tuple(_remap_path_value(value, new_paths) for value in defaults)
                if private != defaults:
                    self._stack.enter_context(patch.object(function, "__defaults__", private))
                kwdefaults = function.__kwdefaults__
                if kwdefaults:
                    private_kw = {k: _remap_path_value(v, new_paths) for k, v in kwdefaults.items()}
                    if private_kw != kwdefaults:
                        self._stack.enter_context(patch.object(function, "__kwdefaults__", private_kw))

        self._assert_no_unredirected_data_paths(app_dir, orig_data_dir)
        self.client = TestClient(app_module.app, base_url="http://127.0.0.1:4200")
        self._stack.callback(self.client.close)

    @staticmethod
    def _assert_no_unredirected_data_paths(app_dir: str, orig_data_dir: str) -> None:
        tests_prefix = os.path.join(app_dir, "tests") + os.sep
        app_norm = os.path.normcase(os.path.abspath(app_dir))
        app_prefix = app_norm + os.sep
        prefix = orig_data_dir + os.sep
        leaked: list[str] = []
        for mod in _app_modules(app_dir):
            mod_file = mod.__dict__.get("__file__", "")
            if mod_file.startswith(tests_prefix):
                continue
            mod_vars = vars(mod)
            for attr, val in list(mod_vars.items()):
                if attr in _READONLY_REPO_ATTRS:
                    continue
                if isinstance(val, (str, Path)) and os.path.isabs(str(val)):
                    sval = os.path.normcase(os.path.abspath(str(val)))
                    if (sval == orig_data_dir or sval.startswith(prefix)) and not (
                        sval == app_norm or sval.startswith(app_prefix)
                    ):
                        leaked.append(f"{mod.__name__}.{attr}={sval}")
            for fn in _iter_module_functions(mod_vars):
                for val in [*(fn.__defaults__ or ()), *(fn.__kwdefaults__ or {}).values()]:
                    if isinstance(val, (str, Path)) and str(val) and os.path.isabs(str(val)):
                        sval = os.path.normcase(os.path.abspath(str(val)))
                        if (sval == orig_data_dir or sval.startswith(prefix)) and not (
                            sval == app_norm or sval.startswith(app_prefix)
                        ):
                            leaked.append(f"{fn.__module__}.{fn.__qualname__} default={sval}")
        if leaked:
            raise AssertionError(f"Unredirected DATA_DIR bindings in IsolatedAppSession: {leaked[:8]}")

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
        after = _snapshot_watched_paths(self._watched_orig_paths)
        touched = [p for p in self._watched_orig_paths if after[p] != self._watched_before[p]]
        self._stack.close()
        if touched:
            raise AssertionError(f"IsolatedAppSession wrote outside its temp folder: {touched}")
