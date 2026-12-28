"""Runtime guard for the api_fuzz scratch server.

The static route scan in tools/api_fuzz/hitogami_routes.py guesses which routes reach
dangerous work. A guess can miss, so the server that Schemathesis fuzzes runs
with this guard, inside the bwrap sandbox of tools/api_fuzz/sandbox.py. The
sandbox is the boundary for files, network, processes and signals; this guard
is the second layer that names the route, and the only check for what the OS
cannot see (the GPU lock, task claims, thread and task starts). Most of it is one audit hook (sys.addaudithook), which sees
the call whatever library made it. It refuses, by raising UnsafeRouteRefused,
and records with the route frames and the stack:

- subprocess: any subprocess, os.system, os.posix_spawn, os.exec* or os.fork,
  and any direct _posixsubprocess.fork_exec (multiprocessing's spawn and
  forkserver start methods use it, and it raises no audit event on 3.10),
  except the startup allow list below;
- network: a socket connect, sendto, bind or name lookup to a host that is not
  loopback, and a Unix socket outside AA2_APIFUZZ_LOCAL_DIR (the run's scratch
  folder), which would reach host services such as D-Bus and the OS keyring;
- write: opening a file for writing, or removing, renaming, linking, chmod-ing
  or creating a directory, outside the allowed roots: the scratch folder, the
  temp folder the server was given (TMPDIR), the guard log's folder (all three
  inside scratch under run.sh), and /dev/null. sqlite3.connect is held to the
  same roots. The open event carries no dir_fd, mkfifo raises no event, and
  non-delete events' paths are read against the current folder whatever dir_fd
  they carry, so the sandbox, not this rule, is what stops such writes. A mkdir
  of a path that already exists is allowed only when it carries no dir_fd. A
  dir_fd delete (os.remove, os.rmdir or shutil.rmtree) is allowed only inside a
  folder that the same HTTP request freshly created under the allowed roots (and
  not renamed in from outside them); every other dir_fd delete is refused;
- signal: os.kill, os.killpg or signal.pthread_kill with any signal but 0
  (signal 0 only asks whether a process exists);
- ctypes: loading a library or looking up a symbol through ctypes once the
  server is armed;
- thread: a thread start after startup, except the server's own pools:
  anyio's worker threads (sync FastAPI handlers, run_in_threadpool) and the
  event loop's default executor (asyncio.to_thread). Work inside them is still
  refused, because every other check here is process-wide;
- task: an asyncio task, a loop callback (call_soon, call_later, call_at,
  call_soon_threadsafe, run_in_executor), asyncio.shield,
  run_coroutine_threadsafe, or a Starlette/FastAPI background task, started
  directly by app code after startup (asyncio.gather and to_thread call these
  from asyncio's own frames and stay allowed);
- app-entry: any call to an app function in APP_ENTRY_POINTS, and the
  construction of a class named there.

ENTRY_POINTS below is the one table of dangerous entry points. The scan in
hitogami_routes.py builds its regex from it, and the self-test fails if the guard
refuses under a rule the table does not name, or the table names a rule the
guard does not enforce.

Threads, asyncio tasks and app entry points are patched rather than audited:
Python 3.10 raises no audit event for them.

Startup ends when run.sh creates the arm file (after /openapi.json answers).
Before that, two things are allowed and recorded as "allowed": threads the
server starts for itself, and subprocesses whose program is in
STARTUP_SUBPROCESS_ALLOW (the app's read-only `git` version lookup). ctypes
loads are allowed at startup too (libraries load their C parts on import).
Everything else is refused at startup as well, so a server that needs more
fails to start and the run stops as a tool error.

Each record is one JSON line in AA2_APIFUZZ_GUARD_LOG. api_fuzz.py triage turns
any refused record into "unsafe route reached X" and exit 2.
"""

from __future__ import annotations

import contextvars
import functools
import importlib.abc
import inspect
import ipaddress
import json
import os
import stat
import sys
import threading
import traceback

# The one table of dangerous entry points (Rule 15). Each rule is a check this
# guard enforces; tools/api_fuzz/hitogami_routes.py builds RISKY_CALLS from the scan
# side of this table and nothing else.
GUARD_RULES = frozenset({"app-entry", "subprocess", "network", "write", "signal", "ctypes", "thread", "task"})
# App functions and classes the guard wraps by name: every call is refused.
# The scan matches each name as text.
APP_ENTRY_POINTS = {
    "check_global_gpu_lock": "GPU lock",
    "claim_gpu_task": "task claim",
    "reserve_background_task": "task claim",
    "activate_background_task_claim": "task claim",
    "register_claimed_background_task": "task claim",
    "schedule_claimed_background_task": "background task",
    "run_claimed_task_worker": "background task",
    "start_claimed_task_thread": "background thread",
    "_make_llm_client": "LLM client",
    "get_engine": "TTS engine",
    "TTSEngine": "TTS engine",
    "start_owned_subprocess": "the app's subprocess entry point",
    "_stream_subprocess_to_logs": "subprocess with streamed logs",
    "_ssh_run": "ssh to a remote host",
}
# Library calls the scan looks for in code: (regex, guard rule that refuses them at runtime).
# "scan-only" rows name model work the guard has no single event for; GPUs are hidden,
# Hugging Face is offline, and the engine and LLM entry points above are refused.
PATTERN_ENTRY_POINTS = (
    (r"subprocess|Popen|os\.system|os\.spawn|os\.fork|multiprocessing|ProcessPoolExecutor|rocm-smi|nvidia-smi",
     "subprocess"),
    (r"paramiko|OpenAI\(|requests\.(post|get)|httpx|urlopen|urllib\.request|socket\.create_connection|keyring"
     r"|huggingface_hub|hf_hub_download|snapshot_download", "network"),
    (r"Thread\(|ThreadPoolExecutor", "thread"),
    (r"add_task|BackgroundTasks|create_task|ensure_future|run_in_executor|start_task", "task"),
    (r"os\.kill|os\.killpg", "signal"),
    (r"load_model|\b_?launch\w*\(|\.generate\(", "scan-only"),
)
# Rules with no scan pattern, and why. Measured on main 2026-12-17: a `ctypes`
# scan pattern excluded 85 of 134 safe routes, all through Windows-only
# branches (export_file_io, windows_export_staging_directory) never taken here.
GUARD_ONLY_RULES = {
    "write": "every route writes files; the guard confines writes to scratch",
    "ctypes": "the app's ctypes calls on route paths are Windows-only branches; the guard refuses any after arming",
}
GUARDED_NAMES = frozenset(APP_ENTRY_POINTS)
STARTUP_SUBPROCESS_ALLOW = frozenset({"git"})
_SUBPROCESS_EVENTS = frozenset({
    "subprocess.Popen", "os.system", "os.posix_spawn", "os.exec", "os.spawn", "os.fork", "os.forkpty", "pty.spawn",
})
_NET_EVENTS = frozenset({"socket.connect", "socket.sendto", "socket.sendmsg", "socket.bind"})
_SIGNAL_EVENTS = frozenset({"os.kill", "os.killpg", "signal.pthread_kill"})
_CTYPES_EVENTS = frozenset({"ctypes.dlopen", "ctypes.dlsym"})
# File-system events and the positions of the arguments that name a path written to.
# A link or symlink writes only its destination; a rename writes both ends.
_FS_WRITE_EVENTS = {
    "os.remove": (0,), "os.rmdir": (0,), "os.mkdir": (0,), "os.chmod": (0,), "os.chown": (0,),
    "os.truncate": (0,), "os.utime": (0,), "os.chflags": (0,), "os.lchflags": (0,), "os.setxattr": (0,),
    "os.removexattr": (0,), "shutil.rmtree": (0,), "os.rename": (0, 1), "os.link": (1,), "os.symlink": (1,),
    "sqlite3.connect": (0,),
}
_DIR_FD_DELETE_EVENTS = frozenset({"os.remove", "os.rmdir", "shutil.rmtree"})
_SQLITE_MEMORY = (":memory:", b":memory:", "", b"")
_WRITE_FLAGS = os.O_WRONLY | os.O_RDWR | os.O_CREAT | os.O_TRUNC | os.O_APPEND
# Third-party modules patched when they are imported: (module, class) whose add_task is refused.
_BACKGROUND_TASK_CLASSES = {"starlette.background": "BackgroundTasks", "fastapi.background": "BackgroundTasks"}
# Route classes whose handle() is patched to record the route being served.
# FastAPI's APIRoute has its own handle(), so both are needed.
_ROUTE_CLASSES = {"starlette.routing": "Route", "fastapi.routing": "APIRoute"}
# The route being served, set by the patched Route.handle. Context
# variables follow the request into its tasks and into asyncio.to_thread and
# anyio worker threads, so a refusal in a worker thread still names its route.
_ROUTE: contextvars.ContextVar[str] = contextvars.ContextVar("apifuzz_route", default="")
# Directory (st_dev, st_ino) pairs freshly created during the current HTTP
# request (under _S.write_roots), and paths renamed into them from outside.
# Each request gets fresh sets in Route.handle, which follow into
# asyncio.to_thread and anyio worker threads.
_REQUEST_DIR_INODES: contextvars.ContextVar[set[tuple[int, int]] | None] = contextvars.ContextVar(
    "apifuzz_request_dir_inodes", default=None
)
_REQUEST_EXCLUDED: contextvars.ContextVar[set[str] | None] = contextvars.ContextVar(
    "apifuzz_request_excluded", default=None
)


class UnsafeRouteRefused(RuntimeError):
    """The api_fuzz guard refused dangerous work while the fuzzed server ran."""


class _State:
    log = ""
    app_dir = ""
    local_dir = ""
    write_roots: tuple = ()
    arm_path = ""
    armed = False


_S = _State()
_lock = threading.Lock()
_dirs_lock = threading.Lock()
_local = threading.local()
_path_cache: dict[str, bool] = {}
_wrapped: dict[int, object] = {}
_app_modules: list = []


def _armed() -> bool:
    if not _S.armed and _S.arm_path and os.path.exists(_S.arm_path):
        _S.armed = True
    return _S.armed


def _is_app_file(filename: str) -> bool:
    hit = _path_cache.get(filename)
    if hit is None:
        hit = (bool(_S.app_dir) and os.path.isabs(filename)
               and os.path.realpath(filename).startswith(_S.app_dir + os.sep))
        _path_cache[filename] = hit
    return hit


def _stack(skip: int) -> list[tuple[str, int, str]]:
    try:
        frame = sys._getframe(skip + 1)
    except ValueError:  # a shallower stack than expected
        frame = None
    out = []
    while frame is not None:
        out.append((frame.f_code.co_filename, frame.f_lineno, frame.f_code.co_name))
        frame = frame.f_back
    out.reverse()  # outermost first
    return out


def _record(kind: str, detail: str, refused: bool, rule: str = "") -> None:
    if getattr(_local, "busy", False):
        return
    _local.busy = True
    try:
        frames = _stack(3)
        rec = {
            "kind": kind,
            "rule": rule,
            "detail": detail[:300],
            "refused": refused,
            "phase": "request" if _S.armed else "startup",
            "route": _ROUTE.get(),
            "thread": threading.current_thread().name,
            "route_frames": [
                f"{os.path.relpath(os.path.realpath(f), _S.app_dir)}:{ln}:{fn}"
                for f, ln, fn in frames if _is_app_file(f) and "/routers/" in os.path.realpath(f)
            ],
            "app_frames": [
                f"{os.path.relpath(os.path.realpath(f), _S.app_dir)}:{ln}:{fn}" for f, ln, fn in frames if _is_app_file(f)
            ][-12:],
            "stack": [f"{os.path.basename(f)}:{ln}:{fn}" for f, ln, fn in frames][-30:],
        }
        line = (json.dumps(rec) + "\n").encode()
        with _lock:
            fd = os.open(_S.log, os.O_WRONLY | os.O_APPEND | os.O_CREAT, 0o600)
            try:
                os.write(fd, line)
            finally:
                os.close(fd)
    except (OSError, ValueError, TypeError):
        # A record that cannot be written is printed to server.log; the refusal still raises.
        traceback.print_exc()
    finally:
        _local.busy = False


def _refuse(rule: str, kind: str, detail: str):
    try:
        _record(kind, detail, True, rule)
    finally:
        raise UnsafeRouteRefused(f"api_fuzz guard refused {kind}: {detail}")


# ------------------------------------------------------------ audit events

def _program(event: str, args) -> str:
    if event == "subprocess.Popen":
        exe, argv = args[0], args[1]
        if exe:
            return os.fsdecode(exe)
        if isinstance(argv, (str, bytes)):
            return os.fsdecode(argv).split()[0] if argv.split() else ""
        return os.fsdecode(argv[0]) if argv else ""
    if event in ("os.posix_spawn", "os.exec"):
        return os.fsdecode(args[0])
    if event == "os.system":
        cmd = os.fsdecode(args[0])
        return cmd.split()[0] if cmd.split() else ""
    return ""


def _is_loopback_host(host) -> bool:
    if host is None or host in ("", b""):
        return True
    if isinstance(host, bytes):
        host = host.decode("ascii", "replace")
    if isinstance(host, int):  # netlink (pid, groups)
        return True
    host = str(host)
    if host == "localhost":
        return True
    try:
        return ipaddress.ip_address(host.split("%")[0]).is_loopback
    except ValueError:
        return False


def _is_loopback_addr(addr) -> bool:
    if isinstance(addr, (str, bytes)):
        # AF_UNIX reaches host services (D-Bus, the OS keyring, systemd) even with
        # no network, so only sockets inside the run's own scratch folder are allowed.
        path = os.fsdecode(addr)
        if not path or path.startswith("\0") or not _S.local_dir:
            return False
        return _under(path, (_S.local_dir,))
    if isinstance(addr, tuple) and addr:
        return _is_loopback_host(addr[0])
    return False


def _under(path, roots) -> bool:
    real = os.path.realpath(os.fsdecode(path))
    return any(real == r or real.startswith(r + os.sep) for r in roots if r)


def _is_allowed_write(path) -> bool:
    if isinstance(path, int) or path is None:  # an already open descriptor
        return True
    try:
        if os.fsdecode(path) == os.devnull:
            return True
        return _under(path, _S.write_roots)
    except (TypeError, ValueError):
        return False


def _resolve_dir_fd(dir_fd: int) -> tuple[str, tuple[int, int]] | None:
    """Return (canonical path, (st_dev, st_ino)) of an open dir fd, or None."""
    if isinstance(dir_fd, bool) or not isinstance(dir_fd, int) or dir_fd < 0:
        return None
    prev_busy = getattr(_local, "busy", False)
    _local.busy = True
    try:
        fd_stat = os.fstat(dir_fd)
        if not stat.S_ISDIR(fd_stat.st_mode):
            return None
        raw = os.readlink(f"/proc/self/fd/{dir_fd}")
        real = os.path.realpath(raw)
        path_stat = os.stat(real)
        if (fd_stat.st_dev, fd_stat.st_ino) != (path_stat.st_dev, path_stat.st_ino):
            return None
        return real, (fd_stat.st_dev, fd_stat.st_ino)
    except OSError:
        return None
    finally:
        _local.busy = prev_busy


def _canonical_entry_path(path) -> str:
    """Canonicalize a path's parent directory without following its final component."""
    decoded = os.fsdecode(path)
    if not decoded or "\0" in decoded:
        return ""
    parent, base = os.path.split(os.path.abspath(decoded))
    return os.path.join(os.path.realpath(parent), base) if base else os.path.realpath(parent)


def _record_created_dir(path) -> None:
    """Record the (st_dev, st_ino) of a directory just created by this request."""
    created = _REQUEST_DIR_INODES.get()
    if created is None or isinstance(path, int) or path is None:
        return
    prev_busy = getattr(_local, "busy", False)
    _local.busy = True
    try:
        real = os.path.realpath(os.fsdecode(path))
        if real in _S.write_roots or not _under(real, _S.write_roots):
            return
        info = os.lstat(real)
        if not stat.S_ISDIR(info.st_mode):
            return
        with _dirs_lock:
            created.add((info.st_dev, info.st_ino))
    except (OSError, TypeError, ValueError):
        return
    finally:
        _local.busy = prev_busy


def _track_request_rmdir(path) -> None:
    """Stop treating a removed directory inode as created by this request."""
    created = _REQUEST_DIR_INODES.get()
    if created is None or isinstance(path, int) or path is None:
        return
    prev_busy = getattr(_local, "busy", False)
    _local.busy = True
    try:
        real = os.path.realpath(os.fsdecode(path))
        info = os.lstat(real)
        key = (info.st_dev, info.st_ino)
    except (OSError, TypeError, ValueError):
        return
    finally:
        _local.busy = prev_busy
    with _dirs_lock:
        created.discard(key)


def _track_request_rename(src, dst) -> None:
    """Remap excluded paths moved under a renamed parent and exclude external sources."""
    created = _REQUEST_DIR_INODES.get()
    excluded = _REQUEST_EXCLUDED.get()
    if created is None or excluded is None:
        return
    if isinstance(src, int) or src is None or isinstance(dst, int) or dst is None:
        return
    prev_busy = getattr(_local, "busy", False)
    _local.busy = True
    try:
        real_src = _canonical_entry_path(src)
        real_dst = _canonical_entry_path(dst)
        if not real_src or not real_dst:
            return
        try:
            src_stat = os.lstat(real_src)
        except OSError:
            src_stat = None
        parent_stat = None
        if src_stat is not None and not stat.S_ISDIR(src_stat.st_mode):
            try:
                parent_stat = os.lstat(os.path.dirname(real_src))
            except OSError:
                parent_stat = None
    except (OSError, TypeError, ValueError):
        return
    finally:
        _local.busy = prev_busy
    with _dirs_lock:
        if src_stat is None:
            src_created = False
        elif stat.S_ISDIR(src_stat.st_mode):
            src_created = ((src_stat.st_dev, src_stat.st_ino) in created
                           and not _under(real_src, excluded))
        else:
            src_created = (parent_stat is not None and stat.S_ISDIR(parent_stat.st_mode)
                           and (parent_stat.st_dev, parent_stat.st_ino) in created
                           and not _under(real_src, excluded))
        prefix = real_src + os.sep
        for item in [p for p in excluded if p == real_src or p.startswith(prefix)]:
            excluded.add(real_dst + item[len(real_src):])
        if not src_created:
            excluded.add(real_dst)


def _is_allowed_request_dir_fd_delete(event: str, path, dir_fd) -> bool:
    """Allow a dir_fd delete only inside a folder created by the same request (#4004)."""
    created = _REQUEST_DIR_INODES.get()
    excluded = _REQUEST_EXCLUDED.get()
    if created is None or excluded is None or isinstance(path, int) or path is None:
        return False
    resolved = _resolve_dir_fd(dir_fd)
    if resolved is None:
        return False
    dir_real, dir_key = resolved
    if not _under(dir_real, _S.write_roots):
        return False
    prev_busy = getattr(_local, "busy", False)
    _local.busy = True
    try:
        rel = os.fsdecode(path)
        if not rel or "\0" in rel or os.path.isabs(rel):
            return False
        rel_clean = rel.rstrip("/") if event in ("os.rmdir", "shutil.rmtree") else rel
        if not rel_clean or ".." in rel_clean.split("/"):
            return False
        parent_rel, base = os.path.split(rel_clean)
        if base in ("", ".", ".."):
            return False
        parent_real = os.path.realpath(os.path.join(dir_real, parent_rel)) if parent_rel else dir_real
        if not _under(parent_real, _S.write_roots):
            return False
        parent_stat = os.lstat(parent_real)
        if not stat.S_ISDIR(parent_stat.st_mode):
            return False
        parent_key = (parent_stat.st_dev, parent_stat.st_ino)
        target = os.path.join(parent_real, base)
        target_key = None
        if event in ("os.rmdir", "shutil.rmtree"):
            target_stat = os.lstat(target)
            if not stat.S_ISDIR(target_stat.st_mode):
                return False
            target_key = (target_stat.st_dev, target_stat.st_ino)
        with _dirs_lock:
            created_snap = frozenset(created)
            excluded_snap = tuple(excluded)
        if not created_snap or dir_key not in created_snap or parent_key not in created_snap:
            return False
        if target_key is not None and target_key not in created_snap:
            return False
        if (_under(dir_real, excluded_snap) or _under(parent_real, excluded_snap)
                or _under(target, excluded_snap)):
            return False
        if event == "os.rmdir" and target_key is not None:
            with _dirs_lock:
                created.discard(target_key)
        return True
    except (OSError, TypeError, ValueError):
        return False
    finally:
        _local.busy = prev_busy


def _check_subprocess(kind: str, prog: str) -> None:
    if not _armed() and os.path.basename(prog) in STARTUP_SUBPROCESS_ALLOW:
        _record(kind, prog, False)
        return
    _refuse("subprocess", kind, prog or kind)


def _audit(event: str, args) -> None:
    if getattr(_local, "busy", False):  # the guard writing its own record
        return
    if event == "open":
        path, mode, flags = args
        writing = (isinstance(mode, str) and any(c in mode for c in "wax+")) or (
            isinstance(flags, int) and flags & _WRITE_FLAGS)
        if writing and not _is_allowed_write(path):
            _refuse("write", event, repr(path))
    elif event in _FS_WRITE_EVENTS:
        if event in _DIR_FD_DELETE_EVENTS:
            dir_fd = args[1] if len(args) > 1 else None
            if dir_fd not in (None, -1):
                if not _is_allowed_request_dir_fd_delete(event, args[0], dir_fd):
                    _refuse("write", event, repr(args[0]))
                return
        for path in (args[i] for i in _FS_WRITE_EVENTS[event] if i < len(args)):
            if event == "sqlite3.connect" and path in _SQLITE_MEMORY:
                continue
            # mkdir of a path that exists creates nothing (EEXIST): app startup's
            # os.makedirs(..., exist_ok=True) on folders of the read-only tree. The
            # event is (path, mode, dir_fd), dir_fd -1 when none was given; with a
            # dir_fd, lexists() would test the wrong folder, so that case gets the
            # normal rule.
            if (event == "os.mkdir" and len(args) > 2 and args[2] in (None, -1)
                    and isinstance(path, (str, bytes, os.PathLike)) and os.path.lexists(path)):
                continue
            if not _is_allowed_write(path):
                _refuse("write", event, repr(path))
        if event == "os.rmdir":
            _track_request_rmdir(args[0])
        elif event == "os.rename" and len(args) >= 2:
            src_fd = args[2] if len(args) > 2 else -1
            dst_fd = args[3] if len(args) > 3 else -1
            if src_fd in (None, -1) and dst_fd in (None, -1):
                _track_request_rename(args[0], args[1])
            else:
                created = _REQUEST_DIR_INODES.get()
                if created is not None:
                    with _dirs_lock:
                        created.clear()
    elif event in _SUBPROCESS_EVENTS:
        _check_subprocess(event, _program(event, args))
    elif event in _NET_EVENTS:
        if len(args) > 1 and not _is_loopback_addr(args[1]):
            _refuse("network", event, repr(args[1]))
    elif event == "socket.getaddrinfo":
        if not _is_loopback_host(args[0]):
            _refuse("network", event, repr(args[0]))
    elif event in _SIGNAL_EVENTS:
        if args[-1] != 0:
            _refuse("signal", event, repr(args))
    elif event in _CTYPES_EVENTS:
        if _armed():
            _refuse("ctypes", event, repr(args)[:200])


def _patch_mkdir() -> None:
    """Record directory inodes only after os.mkdir succeeds (no failed-mkdir poisoning)."""
    orig_mkdir = os.mkdir

    class _MkdirWrapper:
        # A callable instance avoids descriptor binding when pathlib assigns
        # ``mkdir = os.mkdir`` inside ``_NormalAccessor`` on Python 3.10.
        def __call__(self, path, mode: int = 0o777, *, dir_fd=None):
            raw_path = path if isinstance(path, int) else os.fspath(path)
            if dir_fd is None:
                result = orig_mkdir(raw_path, mode)
            else:
                result = orig_mkdir(raw_path, mode, dir_fd=dir_fd)
            if dir_fd in (None, -1) and not getattr(_local, "busy", False):
                _record_created_dir(raw_path)
            return result

    wrapper = _MkdirWrapper()
    functools.update_wrapper(wrapper, orig_mkdir)
    os.mkdir = wrapper  # ty: ignore[invalid-assignment]
    # The app asks `os.mkdir in os.supports_dir_fd` before it saves through a folder
    # handle. Without this line it would take a path that no Linux user gets.
    if orig_mkdir in os.supports_dir_fd:
        os.supports_dir_fd.add(wrapper)
    pathlib_mod = sys.modules.get("pathlib")
    accessor = getattr(pathlib_mod, "_NormalAccessor", None)
    if accessor is not None and getattr(accessor, "mkdir", None) is orig_mkdir:
        accessor.mkdir = wrapper


def _patch_fork_exec() -> None:
    """Wrap _posixsubprocess.fork_exec, which raises no audit event on 3.10.

    subprocess and multiprocessing.util (spawn and forkserver) look the
    function up on the module at call time, so this wrap covers both.
    """
    import _posixsubprocess

    orig = _posixsubprocess.fork_exec

    @functools.wraps(orig)
    def fork_exec(*args, **kwargs):
        exe = args[1][0] if len(args) > 1 and args[1] else (args[0][0] if args and args[0] else b"")
        _check_subprocess("_posixsubprocess.fork_exec", os.fsdecode(exe))
        return orig(*args, **kwargs)

    _posixsubprocess.fork_exec = fork_exec  # ty: ignore[invalid-assignment]


# ------------------------------------------------------------ thread starts
# Python 3.10 raises no audit event for a thread start (that came in 3.13), so
# Thread.start and _thread.start_new_thread are patched instead.

def _is_loop_default_executor_thread(thread) -> bool:
    """A worker of the running event loop's default executor (asyncio.to_thread, run_in_executor(None))."""
    import asyncio
    import concurrent.futures.thread as cft

    target = getattr(thread, "_target", None)
    if getattr(target, "__module__", "") == "asyncio.base_events" and getattr(target, "__name__", "") == "_do_shutdown":
        return True  # loop.shutdown_default_executor() joining that pool at exit
    if target is not cft._worker:
        return False
    try:
        executor = thread._args[0]()
        loop = asyncio.get_running_loop()
    except (AttributeError, IndexError, TypeError, RuntimeError):
        return False
    return executor is not None and executor is getattr(loop, "_default_executor", None)


def _on_thread(kind: str, owner_cls, label: str, thread=None) -> None:
    detail = f"{owner_cls.__module__}.{owner_cls.__qualname__} {label}"
    if not _armed():
        _record(kind, detail, False)
        return
    # The server's own thread pools run request work that the request awaits:
    # anyio's workers (sync handlers, run_in_threadpool) and the event loop's
    # default executor (asyncio.to_thread). Work inside them is still guarded.
    if owner_cls.__module__.startswith("anyio.") or (thread is not None and _is_loop_default_executor_thread(thread)):
        return
    _refuse("thread", kind, detail)


def _patch_threads() -> None:
    import _thread

    orig_start = threading.Thread.start

    @functools.wraps(orig_start)
    def start(self):
        _on_thread("thread", type(self), self.name, self)
        # Thread.start calls threading._start_new_thread, wrapped below; this
        # start was already judged, so that inner call is not judged again.
        _local.in_thread_start = True
        try:
            return orig_start(self)
        finally:
            _local.in_thread_start = False

    threading.Thread.start = start  # ty: ignore[invalid-assignment]
    orig_new = _thread.start_new_thread

    def start_new_thread(function, *args, **kwargs):
        if getattr(_local, "in_thread_start", False):
            return orig_new(function, *args, **kwargs)
        _on_thread("thread", type(function), getattr(function, "__qualname__", repr(function)))
        return orig_new(function, *args, **kwargs)

    # The same builtin is reachable under three names: the deprecated alias
    # _thread.start_new, and threading._start_new_thread, which threading bound
    # at its own import, before the guard was installed.
    _thread.start_new_thread = start_new_thread  # ty: ignore[invalid-assignment]
    _thread.start_new = start_new_thread  # ty: ignore[invalid-assignment]
    vars(threading)["_start_new_thread"] = start_new_thread  # a private name, absent from the stubs


# ------------------------------------------------------------ task starts

def _close_coro(args) -> None:
    if args and inspect.iscoroutine(args[0]):
        args[0].close()


def _task_guard(fn, label: str, method: bool = False):
    if getattr(fn, "__apifuzz_guarded__", False):
        return fn
    skip = 1

    @functools.wraps(fn)
    def wrapper(*args, **kwargs):
        if _armed() and _is_app_file(sys._getframe(skip).f_code.co_filename):
            _close_coro(args[1:] if method else args)
            _refuse("task", "task", label)
        return fn(*args, **kwargs)

    wrapper.__apifuzz_guarded__ = True  # ty: ignore[missing-attribute]
    return wrapper


def _patch_asyncio() -> None:
    import asyncio
    import asyncio.base_events
    import asyncio.tasks

    for name in ("create_task", "ensure_future", "shield", "run_coroutine_threadsafe"):
        wrapped = _task_guard(getattr(asyncio.tasks, name), f"asyncio.{name}")
        setattr(asyncio.tasks, name, wrapped)
        setattr(asyncio, name, wrapped)
    loop_cls = asyncio.base_events.BaseEventLoop
    for name in ("create_task", "call_soon", "call_later", "call_at", "call_soon_threadsafe", "run_in_executor"):
        setattr(loop_cls, name, _task_guard(getattr(loop_cls, name), f"loop.{name}", method=True))


# ------------------------------------------------------------ app entry points

def _guard_callable(fn, label: str):
    if getattr(fn, "__apifuzz_guarded__", False):
        return fn
    if inspect.iscoroutinefunction(fn):
        @functools.wraps(fn)
        async def async_wrapper(*args, **kwargs):
            _refuse("app-entry", "call", label)

        wrapper = async_wrapper
    else:
        @functools.wraps(fn)
        def sync_wrapper(*args, **kwargs):
            _refuse("app-entry", "call", label)

        wrapper = sync_wrapper
    wrapper.__apifuzz_guarded__ = True  # ty: ignore[invalid-assignment]
    return wrapper


def _patch_app_module(module) -> bool:
    """Wrap GUARDED_NAMES defined in this app module. Returns True if it wrapped any."""
    added = False
    mod_name = module.__name__
    for key, obj in list(vars(module).items()):
        if inspect.isclass(obj) and getattr(obj, "__module__", None) == mod_name:
            if key in GUARDED_NAMES and "__init__" in vars(obj):
                orig = vars(obj)["__init__"]
                obj.__init__ = _guard_callable(orig, f"{mod_name}.{key}()")
                added = True
            for meth in GUARDED_NAMES & set(vars(obj)):
                orig = vars(obj)[meth]
                if inspect.isfunction(orig):
                    setattr(obj, meth, _guard_callable(orig, f"{mod_name}.{key}.{meth}"))
                    added = True
        elif key in GUARDED_NAMES and inspect.isfunction(obj) and obj.__module__ == mod_name:
            new = _guard_callable(obj, f"{mod_name}.{key}")
            _wrapped[id(obj)] = new
            setattr(module, key, new)
            added = True
    return added


def _rebind_imported(modules) -> None:
    """Replace names bound to an original guarded function before it was wrapped (circular imports)."""
    for module in modules:
        for key, obj in list(vars(module).items()):
            new = _wrapped.get(id(obj))
            if new is not None and new is not obj:
                setattr(module, key, new)


def _patch_route_handle(module, cls_name: str) -> None:
    route_cls = getattr(module, cls_name, None)
    if route_cls is None or "handle" not in vars(route_cls):
        return
    orig = vars(route_cls)["handle"]

    @functools.wraps(orig)
    async def handle(self, scope, receive, send):
        token = _ROUTE.set(f"{scope.get('method')} {self.path}")
        dirs_token = _REQUEST_DIR_INODES.set(set())
        excluded_token = _REQUEST_EXCLUDED.set(set())
        try:
            return await orig(self, scope, receive, send)
        finally:
            _REQUEST_EXCLUDED.reset(excluded_token)
            _REQUEST_DIR_INODES.reset(dirs_token)
            _ROUTE.reset(token)

    route_cls.handle = handle


def _patch_background_tasks(module, cls_name: str) -> None:
    cls = getattr(module, cls_name, None)
    if cls is not None and "add_task" in vars(cls):
        cls.add_task = _task_guard(vars(cls)["add_task"], f"{module.__name__}.{cls_name}.add_task", method=True)


class _Loader(importlib.abc.Loader):
    def __init__(self, inner, name: str):
        self._inner = inner
        self._name = name

    def __getattr__(self, attr):
        return getattr(self._inner, attr)

    def create_module(self, spec):
        return self._inner.create_module(spec)

    def exec_module(self, module):
        self._inner.exec_module(module)
        if self._name in _ROUTE_CLASSES:
            _patch_route_handle(module, _ROUTE_CLASSES[self._name])
            return
        if self._name in _BACKGROUND_TASK_CLASSES:
            _patch_background_tasks(module, _BACKGROUND_TASK_CLASSES[self._name])
            return
        _app_modules.append(module)
        if _patch_app_module(module):
            _rebind_imported(_app_modules)
        else:
            _rebind_imported([module])


class _Finder(importlib.abc.MetaPathFinder):
    def find_spec(self, name, path, target=None):
        for finder in sys.meta_path:
            if finder is self or not hasattr(finder, "find_spec"):
                continue
            spec = finder.find_spec(name, path, target)
            if spec is not None:
                break
        else:
            return None
        loader = spec.loader
        if loader is not None and hasattr(loader, "exec_module") and (
            name in _BACKGROUND_TASK_CLASSES or name in _ROUTE_CLASSES
            or (spec.origin and _is_app_file(spec.origin))
        ):
            spec.loader = _Loader(loader, name)
        return spec


def install() -> None:
    _S.log = os.environ["AA2_APIFUZZ_GUARD_LOG"]
    _S.app_dir = os.path.realpath(os.environ.get("AA2_APIFUZZ_APP_DIR") or os.getcwd())
    _S.arm_path = os.environ.get("AA2_APIFUZZ_GUARD_ARM", "")
    local = os.environ.get("AA2_APIFUZZ_LOCAL_DIR")
    _S.local_dir = os.path.realpath(local) if local else ""
    tmp = os.environ.get("TMPDIR")
    _S.write_roots = tuple(r for r in (
        _S.local_dir, os.path.realpath(tmp) if tmp else "", os.path.dirname(os.path.realpath(_S.log)),
    ) if r)
    # `import ctypes` itself loads the Python library (ctypes.pythonapi). Load it now,
    # at startup, so a route that only imports a module using ctypes is not refused.
    import ctypes  # noqa: F401

    _patch_threads()
    _patch_mkdir()
    _patch_fork_exec()
    _patch_asyncio()
    sys.meta_path.insert(0, _Finder())
    sys.addaudithook(_audit)
    _record("installed", f"pid {os.getpid()} app {_S.app_dir}", False)
