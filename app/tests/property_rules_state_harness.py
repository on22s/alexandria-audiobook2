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


def _is_in(path: str, folder: str) -> bool:
    return (path + os.sep).startswith(folder.rstrip(os.sep) + os.sep)


def _remap_path_value(value, places: list[tuple[str, Path]], program_dir: str):
    """Move an absolute path from its real place into the private folder; everything else stays.

    The first place that holds the path decides. The program's own files stay, also if the data folder is the checkout.
    """
    if not isinstance(value, (str, Path)) or not os.path.isabs(value):
        return value
    path = os.path.abspath(value)
    folded = os.path.normcase(path)
    for real, private in places:
        if _is_in(folded, real):
            if _is_in(folded, program_dir) and _is_in(program_dir, real):
                return value
            return type(value)(os.path.normpath(os.path.join(private, os.path.relpath(path, real))))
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


_WRITE_FLAGS = os.O_WRONLY | os.O_RDWR | os.O_CREAT | os.O_TRUNC | os.O_APPEND
_REMOVE_EVENTS = frozenset({"os.remove", "os.rmdir", "os.truncate", "os.rename"})
_CREATE_EVENTS = frozenset({"os.mkdir", "os.link", "os.symlink"})
_open_sessions: list["IsolatedAppSession"] = []


def _get_changed_paths(event: str, args: tuple) -> list[str]:
    """Return the absolute paths that this audit event is about to change on the disk."""
    if event == "open":
        paths = args[:1] if (args[2] or 0) & _WRITE_FLAGS else ()
    elif event == "os.rename":
        paths = args[:2]
    else:  # link and symlink name their new file second
        paths = args[1:2] if event in ("os.link", "os.symlink") else args[:1]
    found = [os.fsdecode(path) for path in paths if isinstance(path, (str, bytes, os.PathLike))]
    # makedirs(exist_ok=True) on a folder that is there, and a remove that finds nothing, change nothing.
    if event in _CREATE_EVENTS:
        found = [path for path in found if not os.path.lexists(path)]
    elif event in _REMOVE_EVENTS and found and not os.path.lexists(found[0]):
        found = []
    return [os.path.normcase(os.path.abspath(path)) for path in found if os.path.isabs(path)]


def _record_real_writes(event: str, args: tuple) -> None:
    """Only this process counts: a running app or a second test run may use the same checkout."""
    if _open_sessions and (event == "open" or event in _CREATE_EVENTS or event in _REMOVE_EVENTS):
        for path in _get_changed_paths(event, args):
            for session in _open_sessions:
                session.record_write(path)


sys.addaudithook(_record_real_writes)  # Python can't remove a hook; without an open session it returns at once.


class IsolatedAppSession:
    """Self-contained FastAPI ``TestClient`` wired to a private temporary ``DATA_DIR``."""

    def __init__(self, seed_fn=None):
        import app as app_module
        import core
        from fastapi.testclient import TestClient
        import project
        from routers import editor

        self._stack = ExitStack()
        try:
            self._set_up(app_module, core, TestClient, project, editor, seed_fn)
        except BaseException:
            self._stack.close()  # the other tests of the shard get the real paths back
            raise

    def _set_up(self, app_module, core, TestClient, project, editor, seed_fn) -> None:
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
        # A temporary folder inside the data folder holds no real data (this session's folder, Hypothesis's cache): it stays.
        temp_dir, real_data_dir = (os.path.normcase(os.path.abspath(path)) for path in (tempfile.gettempdir(), core.DATA_DIR))
        own_dir = tempfile.gettempdir() if temp_dir != real_data_dir and _is_in(temp_dir, real_data_dir) else self.data_dir
        # If the data folder is the checkout, as in CI, the settings and the uploads are in app/, beside the program.
        places = [(os.path.normcase(os.path.abspath(real)), private) for real, private in (
            (own_dir, own_dir),
            (core.CONFIG_PATH, self.data_dir / "config.json"),
            (core.UPLOADS_DIR, self.data_dir / "uploads"),
            (core.DATA_DIR, self.data_dir),
        )]
        program_dir = os.path.normcase(app_dir)
        orig_manager = core.project_manager
        self.manager = project.ProjectManager(str(self.data_dir))

        def move(value):
            return _remap_path_value(value, places, program_dir)

        self._move = move

        self._stack.enter_context(patch.dict(os.environ, {
            "ALEXANDRIA_DATA_DIR": str(self.data_dir),
            "GPU_LOCK": str(self.data_dir / "_gpu.lock"),
        }))
        tests_prefix = os.path.join(app_dir, "tests") + os.sep
        for mod in _app_modules(app_dir):
            mod_vars = vars(mod)
            if mod_vars["__file__"].startswith(tests_prefix):
                continue
            for attr, val in list(mod_vars.items()):
                if attr not in _READONLY_REPO_ATTRS and not attr.startswith("__"):
                    moved = move(val)
                    if moved is not val:
                        self._stack.enter_context(patch.object(mod, attr, moved))
            if mod_vars.get("project_manager") is orig_manager:
                self._stack.enter_context(patch.object(mod, "project_manager", self.manager))
            if mod.__name__ in ("generate_script", "badigadi_artifacts", "badigadi_llm") and "get_response_log_path" in mod_vars:
                self._stack.enter_context(patch.object(
                    mod,
                    "get_response_log_path",
                    side_effect=lambda filename="llm_responses.log": str(self.data_dir / "logs" / filename),
                ))
            # A default argument keeps its path from import time, e.g. core._script_line_counts(path=SCRIPT_PATH).
            for function in _iter_module_functions(mod_vars):
                defaults = function.__defaults__ or ()
                private = tuple(move(value) for value in defaults)
                if private != defaults:
                    self._stack.enter_context(patch.object(function, "__defaults__", private))
                kwdefaults = function.__kwdefaults__
                if kwdefaults:
                    private_kw = {k: move(v) for k, v in kwdefaults.items()}
                    if private_kw != kwdefaults:
                        self._stack.enter_context(patch.object(function, "__kwdefaults__", private_kw))

        self._real_writes: list[str] = []
        _open_sessions.append(self)
        self._stack.callback(_open_sessions.remove, self)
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

    def record_write(self, path: str) -> None:
        if os.path.normcase(self._move(path)) != path and "__pycache__" not in path:
            self._real_writes.append(path)

    def close(self) -> None:
        self._stack.close()
        if self._real_writes:
            raise AssertionError(f"IsolatedAppSession wrote outside its temp folder: {sorted(set(self._real_writes))}")
