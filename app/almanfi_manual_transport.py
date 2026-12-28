"""The manual LLM transport: a person answers each request through a file queue.

Part of the llm_provider split (#4403).
"""

import errno
import json
import logging
import math
import os
from contextlib import suppress
import stat
import threading
import time
from types import SimpleNamespace

from json_metadata import get_unique_json_object
from manual_llm_context import ensure_manual_request_active
from almanfi_json_limits import _MAX_JSON_DEPTH, _is_json_nesting_deeper_than

MANUAL_DIR_NAME = "manual_llm"
# A child that runs with a private ALEXANDRIA_DATA_DIR (the book test, #1920)
# still asks its manual-transport questions where the page reads and answers them.
MANUAL_DATA_DIR_ENV = "ALEXANDRIA_MANUAL_LLM_DATA_DIR"
_MAX_MANUAL_JSON_DEPTH = _MAX_JSON_DEPTH
_MAX_MANUAL_JSON_BYTES = 64 * 1024 * 1024
_manual_request_owners = {}
_manual_request_owners_lock = threading.Lock()


class _RejectedManualJsonError(ValueError):
    """Manual queue JSON exceeded depth, size, or finite-number bounds."""


class _IrregularManualFileError(OSError):
    """A link, pipe or folder stands where a manual queue file belongs."""


def _reject_manual_json_constant(value):
    raise _RejectedManualJsonError(f"Non-finite JSON constant is not allowed: {value}")


def _parse_manual_json_float(value):
    parsed = float(value)
    if not math.isfinite(parsed):
        raise _RejectedManualJsonError(f"Non-finite JSON float is not allowed: {value}")
    return parsed


def _parse_manual_json_int(value):
    try:
        return int(value)
    except ValueError as error:
        raise _RejectedManualJsonError("JSON integer has too many digits") from error


def _parse_manual_json_object(pairs):
    try:
        return get_unique_json_object(pairs)
    except ValueError as error:
        raise _RejectedManualJsonError("Duplicate JSON fields are not allowed") from error


def _open_manual_json_nofollow(path, flags):
    """Open one bounded regular manual-queue file without following leaf symlinks or blocking."""
    nofollow = getattr(os, "O_NOFOLLOW", 0)
    before = None
    if not nofollow:
        before = os.lstat(path)
        if not stat.S_ISREG(before.st_mode):
            raise _IrregularManualFileError(errno.EINVAL, "Manual LLM queue file must be a regular file")
    open_flags = flags | nofollow | getattr(os, "O_NONBLOCK", 0)
    try:
        fd = os.open(path, open_flags)
    except OSError as error:
        if error.errno == errno.ELOOP:
            raise _IrregularManualFileError(errno.ELOOP, "Manual LLM queue file must be a regular file") from error
        raise
    try:
        info = os.fstat(fd)
        if not stat.S_ISREG(info.st_mode):
            raise _IrregularManualFileError(errno.EINVAL, "Manual LLM queue file must be a regular file")
        # Cloud, WebDAV and FUSE drives report no file IDs (0): both calls then agree,
        # and the two regular-file checks are what is left.
        if before is not None and (before.st_dev, before.st_ino) != (info.st_dev, info.st_ino):
            raise BlockingIOError(errno.EAGAIN, "Manual LLM queue file changed while opening")
        if info.st_size > _MAX_MANUAL_JSON_BYTES:
            raise _RejectedManualJsonError("Manual LLM queue file exceeds size limit")
    except BaseException:
        os.close(fd)
        raise
    return fd


def _read_manual_json_locked(path):
    """Read and parse one manual-queue JSON file with bounded depth, size, and finite numbers."""
    try:
        with open(path, "r", encoding="utf-8", opener=_open_manual_json_nofollow) as handle:
            buffer = getattr(handle, "buffer", None)
            if buffer is not None:
                raw_bytes = buffer.read(_MAX_MANUAL_JSON_BYTES + 1)
                if len(raw_bytes) > _MAX_MANUAL_JSON_BYTES:
                    raise _RejectedManualJsonError("Manual LLM queue file exceeds size limit")
                raw = raw_bytes.decode("utf-8")
            else:
                raw = handle.read(_MAX_MANUAL_JSON_BYTES + 1)
                if len(raw.encode("utf-8")) > _MAX_MANUAL_JSON_BYTES:
                    raise _RejectedManualJsonError("Manual LLM queue file exceeds size limit")
        if _is_json_nesting_deeper_than(raw, _MAX_MANUAL_JSON_DEPTH):
            raise _RejectedManualJsonError("Manual LLM queue file exceeds nesting depth limit")
        return json.loads(
            raw,
            object_pairs_hook=_parse_manual_json_object,
            parse_float=_parse_manual_json_float,
            parse_int=_parse_manual_json_int,
            parse_constant=_reject_manual_json_constant,
        )
    except RecursionError as error:
        raise _RejectedManualJsonError("Manual LLM queue file exceeds recursion limit") from error


def manual_llm_dir(data_dir):
    return os.path.join(data_dir, MANUAL_DIR_NAME)


def read_manual_pending_locked(path):
    """Read an occupied slot strictly while the caller holds its file lock."""
    try:
        pending = _read_manual_json_locked(path)
        if not isinstance(pending, dict) or not isinstance(pending.get("id"), str) or not pending["id"]:
            raise ValueError("Invalid manual LLM pending request")
        return pending
    except FileNotFoundError:
        return None
    except OSError as error:
        from core import AppError
        raise AppError(503, "The pending manual LLM request could not be read. Try again.",
                       key="error.manual_llm.pending_read_failed") from error
    except ValueError as error:
        from core import AppError
        raise AppError(503, "The manual LLM request file manual_llm/pending.json in the data directory is corrupt. "
                       "Cancel the manual request (or restart the app), then delete or rename "
                       "this file before trying again.", key="error.manual_llm.pending_corrupt") from error


def get_manual_llm_data_dir():
    """The data directory whose manual_llm/ the page serves: an explicit parent
    directory for isolated children, otherwise this process's data directory.

    Any child started with a private ALEXANDRIA_DATA_DIR must also set
    MANUAL_DATA_DIR_ENV to the app's data directory, or a Manual LLM's requests
    land where no page reads them and the run waits forever (#1920)."""
    from utils import get_runtime_data_dir
    configured = os.environ.get(MANUAL_DATA_DIR_ENV, "").strip()
    if configured:
        # The same admitted spelling the server uses for manual_llm_dir(DATA_DIR).
        from direct_path_admission import get_direct_spelling
        return get_direct_spelling(configured)
    return get_runtime_data_dir(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def get_manual_process_identity(pid):
    """Read a kernel birth identity, never just a reusable process number."""
    import sys
    if os.name == "nt":
        import ctypes
        from ctypes import wintypes
        api = ctypes.WinDLL("kernel32", use_last_error=True)
        api.OpenProcess.argtypes = [ctypes.c_uint32, ctypes.c_int, ctypes.c_uint32]
        api.OpenProcess.restype = ctypes.c_void_p
        api.WaitForSingleObject.argtypes = [ctypes.c_void_p, ctypes.c_uint32]
        api.WaitForSingleObject.restype = ctypes.c_uint32
        api.GetProcessTimes.argtypes = [ctypes.c_void_p] + [ctypes.POINTER(wintypes.FILETIME)] * 4
        api.GetProcessTimes.restype = ctypes.c_int
        api.CloseHandle.argtypes = [ctypes.c_void_p]
        api.CloseHandle.restype = ctypes.c_int
        handle = api.OpenProcess(0x101000, False, pid)  # SYNCHRONIZE + QUERY_LIMITED_INFORMATION
        if not handle:
            error = ctypes.get_last_error()
            if error == 87:
                return None
            raise OSError(error, "Cannot inspect manual LLM request owner")
        try:
            status = api.WaitForSingleObject(handle, 0)
            if status == 0:
                return None
            if status != 258:
                raise OSError(ctypes.get_last_error(), "Cannot query manual LLM request owner")
            times = [wintypes.FILETIME() for _ in range(4)]
            if not api.GetProcessTimes(handle, *(ctypes.byref(value) for value in times)):
                raise OSError(ctypes.get_last_error(), "Cannot read manual LLM owner creation time")
            return "windows:" + str((times[0].dwHighDateTime << 32) | times[0].dwLowDateTime)
        finally:
            api.CloseHandle(handle)
    if sys.platform.startswith("linux"):
        from subprocess_ownership import get_process_identity
        try:
            return "linux:" + get_process_identity(pid)
        except (FileNotFoundError, ProcessLookupError):
            return None
    import subprocess
    result = subprocess.run(["ps", "-p", str(pid), "-o", "lstart="],
                            capture_output=True, text=True, timeout=5)
    if result.returncode == 1 and not result.stdout.strip():
        return None
    if result.returncode or not result.stdout.strip():
        raise OSError("Cannot read manual LLM owner creation time")
    return "posix:" + result.stdout.strip()


def is_manual_request_owner_alive(pending):
    """Whether a queued manual request still has a process to receive it."""
    pid = pending.get("owner_pid") if isinstance(pending, dict) else None
    if not isinstance(pid, int) or isinstance(pid, bool) or pid < 1:
        return False  # a legacy request cannot be tied to a live owner
    if pid == os.getpid():
        request_id = pending.get("id")
        if not isinstance(request_id, str):
            return False
        with _manual_request_owners_lock:
            owner = _manual_request_owners.get(request_id)
        return bool(owner is not None and owner.ident == pending.get("owner_thread")
                    and owner.is_alive())
    identity = pending.get("owner_process_identity")
    if not isinstance(identity, str) or not identity:
        return False
    return get_manual_process_identity(pid) == identity


class ManualClient:
    """The user is the model (issue #593).

    Same surface the pipelines use - client.chat.completions.create(...) ->
    choices[0].message.content - but no HTTP: each request is written to
    <data_dir>/manual_llm/pending.json, the call blocks until a
    response.json with the same id appears (the Script tab's Submit, or a
    user's own script through /api/manual_llm/response), and the reply is
    returned as the model's content. Nothing about validation, retries or
    checkpoints changes: a bad paste is a rejected attempt, and the retry
    prompt becomes the next pending request. No timeout on purpose - the run
    waits for a person; Cancel kills the run and clears the files."""

    POLL_SECONDS = 0.5

    def __init__(self, data_dir):
        self.dir = manual_llm_dir(data_dir)
        self.sequence = 0
        self.chat = _ManualChat(self)

    @property
    def pending_path(self):
        return os.path.join(self.dir, "pending.json")

    @property
    def response_path(self):
        return os.path.join(self.dir, "response.json")

    def with_options(self, **_kwargs):
        return self

    def close(self):
        pass

    def create(self, **kwargs):
        import uuid
        from types import SimpleNamespace
        from utils import atomic_json_write, file_lock
        os.makedirs(self.dir, exist_ok=True)
        self.sequence += 1
        request = {
            "id": uuid.uuid4().hex, "sequence": self.sequence, "created": time.time(),
            "owner_pid": os.getpid(), "owner_thread": threading.get_ident(),
            "owner_process_identity": get_manual_process_identity(os.getpid()),
            "model": kwargs.get("model"), "messages": kwargs.get("messages") or [],
            "params": {**{key: value for key, value in kwargs.items()
                          if key not in ("model", "messages", "timeout",
                                         "extra_headers", "extra_query")},
                       "temperature": kwargs.get("temperature"),
                       "max_tokens": kwargs.get("max_tokens"),
                       "json_schema": bool(kwargs.get("response_format"))},
        }
        with _manual_request_owners_lock:
            _manual_request_owners[request["id"]] = threading.current_thread()
        claimed = False
        request_failed = False
        try:
            # The one visible prompt is a queue slot shared by all clients. Hold
            # the short file lock only while claiming it; human replies can take
            # hours, so the lock must not span the wait.
            while True:
                ensure_manual_request_active()
                with file_lock(self.pending_path):
                    ensure_manual_request_active()
                    pending = read_manual_pending_locked(self.pending_path)
                    if pending is None or not is_manual_request_owner_alive(pending):
                        try:
                            os.remove(self.response_path)
                        except FileNotFoundError:
                            pass
                        atomic_json_write(request, self.pending_path, allow_nonatomic_fallback=False)
                        claimed = True
                        break
                time.sleep(self.POLL_SECONDS)
            while True:
                ensure_manual_request_active()
                with file_lock(self.pending_path):
                    try:
                        response = _read_manual_json_locked(self.response_path)
                    except (_RejectedManualJsonError, _IrregularManualFileError):
                        print("Warning: manual LLM response is invalid or exceeds limits; waiting for a valid reply.")
                        with suppress(FileNotFoundError):
                            os.remove(self.response_path)
                    except (FileNotFoundError, BlockingIOError, ValueError):
                        pass
                    else:
                        if not isinstance(response, dict):
                            print("Warning: manual LLM response must be a JSON object; waiting for a valid reply.")
                            os.remove(self.response_path)
                        elif response.get("id") != request["id"]:
                            os.remove(self.response_path)
                        else:
                            break
                time.sleep(self.POLL_SECONDS)
            content = str(response.get("content") or "")
            return SimpleNamespace(
                choices=[SimpleNamespace(message=SimpleNamespace(content=content, reasoning_content=None),
                                         finish_reason="stop")],
                usage=None, model=request["model"])
        except BaseException:
            request_failed = True
            raise
        finally:
            with _manual_request_owners_lock:
                _manual_request_owners.pop(request["id"], None)
            if claimed:
                from core import AppError, logger
                from review_startup import emit_diagnostic_log
                with file_lock(self.pending_path):
                    # Only the request owner may release this queue slot.
                    try:
                        current = read_manual_pending_locked(self.pending_path)
                    except AppError as error:
                        emit_diagnostic_log(logger.name, logging.ERROR,
                                            "Manual LLM request %s could not retire its pending slot (%s).",
                                            request["id"], error.message_key)
                        if not request_failed:
                            raise
                    else:
                        if current is not None and current.get("id") == request["id"]:
                            try:
                                os.remove(self.response_path)
                            except FileNotFoundError:
                                pass
                            os.remove(self.pending_path)


class _ManualChat:
    def __init__(self, client):
        self.completions = SimpleNamespace(create=client.create)
