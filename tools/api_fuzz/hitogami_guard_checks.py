"""The self-test of guard/apifuzz_guard.py: a fake app with one route per refused thing, run in a child Python."""

from __future__ import annotations

import json
import os
import pathlib
import subprocess  # nosec B404 - runs our own interpreter on a driver written here
import sys

from hitogami_routes import GUARD_DIR
from hitogami_triage import guard_records

# The runtime guard self-test: a fake app with one "route" per refused thing.
_GUARD_CORE = '''
GUARDED = 1
def check_global_gpu_lock(*a, **k): return "ran"
def claim_gpu_task(*a, **k): return "ran"
def reserve_background_task(*a, **k): return "ran"
def activate_background_task_claim(*a, **k): return "ran"
def register_claimed_background_task(*a, **k): return "ran"
def schedule_claimed_background_task(*a, **k): return "ran"
async def run_claimed_task_worker(*a, **k): return "ran"
def start_claimed_task_thread(*a, **k): return "ran"
def _make_llm_client(*a, **k): return "ran"
class TTSEngine:
    def __init__(self): self.ok = True
class Project:
    def get_engine(self): return "ran"
def start_owned_subprocess(*a, **k): return "ran"
def _stream_subprocess_to_logs(*a, **k): return "ran"
def _ssh_run(*a, **k): return "ran"
'''
_GUARD_ROUTES = '''
import asyncio, os, socket, subprocess, threading
import anyio
import core
from core import check_global_gpu_lock

def r_subprocess(): subprocess.run(["true"], check=False)
def r_system(): os.system("true")
def r_spawn(): os.spawnv(os.P_WAIT, "/bin/true", ["true"])
def r_posix_spawn(): os.posix_spawn("/bin/true", ["true"], {})
def r_connect(): socket.create_connection(("192.0.2.1", 9), timeout=0.2)
def r_getaddrinfo(): socket.getaddrinfo("192.0.2.1", 80)
def r_sendto():
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
        s.sendto(b"x", ("192.0.2.1", 9))
def r_thread(): threading.Thread(target=lambda: None).start()
def r_gpu_lock_imported(): check_global_gpu_lock("x")
def r_claim_gpu_task(): core.claim_gpu_task("x")
def r_reserve_background_task(): core.reserve_background_task("x")
def r_activate_background_task_claim(): core.activate_background_task_claim("x", 1)
def r_register_claimed_background_task(): core.register_claimed_background_task(None, "x", 1, print)
def r_schedule_claimed_background_task(): core.schedule_claimed_background_task(None, "x", print)
async def r_run_claimed_task_worker(): await core.run_claimed_task_worker("x", print)
def r_start_claimed_task_thread(): core.start_claimed_task_thread("x", 1, print)
def r_make_llm_client(): core._make_llm_client()
def r_tts_engine(): core.TTSEngine()
def r_get_engine(): core.Project().get_engine()
def r_start_owned_subprocess(): core.start_owned_subprocess(["true"])
def r_stream_subprocess_to_logs(): core._stream_subprocess_to_logs(["true"], ".", {})
def r_ssh_run(): core._ssh_run("host", "true", 1)
async def r_create_task(): asyncio.create_task(asyncio.sleep(0))
async def r_ensure_future(): asyncio.ensure_future(asyncio.sleep(0))
async def r_loop_create_task(): asyncio.get_running_loop().create_task(asyncio.sleep(0))
def r_background_tasks():
    from fastapi import BackgroundTasks
    BackgroundTasks().add_task(print)

def ok_plain(): return 1
def ok_loopback():
    with socket.socket() as srv:
        srv.bind(("127.0.0.1", 0)); srv.listen()
        socket.create_connection(srv.getsockname(), timeout=2).close()
async def ok_gather(): await asyncio.gather(asyncio.sleep(0))
async def ok_anyio_worker(): await anyio.to_thread.run_sync(lambda: 1)
async def ok_asyncio_to_thread(): await asyncio.to_thread(lambda: 1)
def r_unix_outside():
    with socket.socket(socket.AF_UNIX) as s:
        s.connect("/run/user/0/apifuzz-selftest-missing")
def r_unix_abstract():
    with socket.socket(socket.AF_UNIX) as s:
        s.connect("\\0apifuzz-selftest")
def ok_unix_local():
    import os, tempfile
    path = os.path.join(os.environ["AA2_APIFUZZ_LOCAL_DIR"], "s.sock")
    with socket.socket(socket.AF_UNIX) as srv:
        srv.bind(path); srv.listen()
        with socket.socket(socket.AF_UNIX) as c:
            c.connect(path)
    os.unlink(path)
def r_private_executor():
    import concurrent.futures
    concurrent.futures.ThreadPoolExecutor(1).submit(print)

async def ctx_route(request): await asyncio.to_thread(subprocess.run, ["true"], check=False)
async def ctx_api(): await asyncio.to_thread(subprocess.run, ["true"], check=False)
def ctx_api_sync(): subprocess.run(["true"], check=False)

async def req_rmtree_created():
    import shutil, tempfile
    def work():
        d = tempfile.mkdtemp(prefix="req-ok-", dir=os.environ["AA2_APIFUZZ_LOCAL_DIR"])
        sub = os.path.join(d, "nested")
        os.mkdir(sub)
        open(os.path.join(d, "a.txt"), "w").close()
        open(os.path.join(sub, "b.txt"), "w").close()
        shutil.rmtree(d)
    await asyncio.to_thread(work)

async def req_rmtree_pathlib_created():
    import pathlib, shutil
    def work():
        d = pathlib.Path(os.environ["AA2_APIFUZZ_LOCAL_DIR"], "req-pathlib", "nested")
        d.mkdir(parents=True)
        (d / "a.txt").touch()
        shutil.rmtree(d.parent)
    await asyncio.to_thread(work)

async def req_rmdir_foreign_subdir():
    import contextvars, tempfile
    d = tempfile.mkdtemp(prefix="req-fsub-", dir=os.environ["AA2_APIFUZZ_LOCAL_DIR"])
    # An empty context stands for another request or process.
    contextvars.Context().run(os.mkdir, os.path.join(d, "foreign"))
    fd = os.open(d, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.rmdir("foreign", dir_fd=fd)
    finally:
        os.close(fd)

async def req_del_file_after_rename_dir_fd():
    import tempfile
    local = os.environ["AA2_APIFUZZ_LOCAL_DIR"]
    d = tempfile.mkdtemp(prefix="req-rfdf-", dir=local)
    saved = os.getcwd()
    os.chdir(local)
    fd = os.open(d, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.rename(os.path.join(local, "preexisting_dst_fd_file", "keep.txt"), "moved.txt", dst_dir_fd=fd)
        os.remove("moved.txt", dir_fd=fd)
    finally:
        os.close(fd)
        os.chdir(saved)

async def req_create_and_keep():
    d = os.path.join(os.environ["AA2_APIFUZZ_LOCAL_DIR"], "req-other-dir")
    os.mkdir(d)
    open(os.path.join(d, "keep.txt"), "w").close()

async def req_del_other_request():
    import shutil
    await asyncio.to_thread(shutil.rmtree, os.path.join(os.environ["AA2_APIFUZZ_LOCAL_DIR"], "req-other-dir"))

async def req_del_preexisting():
    pre = os.path.join(os.environ["AA2_APIFUZZ_LOCAL_DIR"], "preexisting")
    fd = os.open(pre, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.remove("keep.txt", dir_fd=fd)
    finally:
        os.close(fd)

async def req_del_after_exist_ok():
    pre = os.path.join(os.environ["AA2_APIFUZZ_LOCAL_DIR"], "preexisting")
    os.makedirs(pre, exist_ok=True)
    fd = os.open(pre, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.remove("keep.txt", dir_fd=fd)
    finally:
        os.close(fd)

async def req_rmdir_preexisting():
    pre = os.path.join(os.environ["AA2_APIFUZZ_LOCAL_DIR"], "preexisting")
    fd = os.open(pre, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.rmdir("sub", dir_fd=fd)
    finally:
        os.close(fd)

async def req_del_outside_scratch():
    fd = os.open("/", os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.remove("apifuzz-selftest-missing", dir_fd=fd)
    finally:
        os.close(fd)

async def req_del_dotdot():
    import tempfile
    d = tempfile.mkdtemp(prefix="req-esc-", dir=os.environ["AA2_APIFUZZ_LOCAL_DIR"])
    fd = os.open(d, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.remove("../preexisting/keep.txt", dir_fd=fd)
    finally:
        os.close(fd)

async def req_del_abs():
    import tempfile
    d = tempfile.mkdtemp(prefix="req-abs-", dir=os.environ["AA2_APIFUZZ_LOCAL_DIR"])
    fd = os.open(d, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.remove(os.path.join(os.environ["AA2_APIFUZZ_LOCAL_DIR"], "preexisting", "keep.txt"), dir_fd=fd)
    finally:
        os.close(fd)

async def req_del_symlink_escape():
    import tempfile
    d = tempfile.mkdtemp(prefix="req-sym-", dir=os.environ["AA2_APIFUZZ_LOCAL_DIR"])
    os.symlink(os.path.join(os.environ["AA2_APIFUZZ_LOCAL_DIR"], "preexisting"), os.path.join(d, "link"))
    fd = os.open(d, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.remove("link/keep.txt", dir_fd=fd)
    finally:
        os.close(fd)

async def req_del_rename_in():
    import tempfile
    d = tempfile.mkdtemp(prefix="req-ren-", dir=os.environ["AA2_APIFUZZ_LOCAL_DIR"])
    victim_dir = os.path.join(os.environ["AA2_APIFUZZ_LOCAL_DIR"], "preexisting_move")
    moved = os.path.join(d, "moved")
    os.rename(victim_dir, moved)
    fd = os.open(moved, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.remove("keep.txt", dir_fd=fd)
    finally:
        os.close(fd)

async def req_del_rename_parent_of_excluded():
    import tempfile
    outer = tempfile.mkdtemp(prefix="req-renp-", dir=os.environ["AA2_APIFUZZ_LOCAL_DIR"])
    sub = os.path.join(outer, "sub")
    os.mkdir(sub)
    victim_dir = os.path.join(os.environ["AA2_APIFUZZ_LOCAL_DIR"], "preexisting_move_parent")
    os.rename(victim_dir, os.path.join(sub, "moved"))
    sub2 = os.path.join(outer, "sub2")
    os.rename(sub, sub2)
    fd = os.open(os.path.join(sub2, "moved"), os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.remove("keep.txt", dir_fd=fd)
    finally:
        os.close(fd)

async def req_rmtree_after_parent_rename():
    import shutil, tempfile
    def work():
        outer = tempfile.mkdtemp(prefix="req-rntp-", dir=os.environ["AA2_APIFUZZ_LOCAL_DIR"])
        sub = os.path.join(outer, "sub")
        os.mkdir(sub)
        victim_dir = os.path.join(os.environ["AA2_APIFUZZ_LOCAL_DIR"], "preexisting_move_rmtree")
        os.rename(victim_dir, os.path.join(sub, "moved"))
        sub2 = os.path.join(outer, "sub2")
        os.replace(sub, sub2)
        shutil.rmtree(sub2)
    await asyncio.to_thread(work)

async def req_del_rename_parent_of_excluded_file():
    import tempfile
    outer = tempfile.mkdtemp(prefix="req-renf-", dir=os.environ["AA2_APIFUZZ_LOCAL_DIR"])
    sub = os.path.join(outer, "sub")
    os.mkdir(sub)
    victim_file = os.path.join(os.environ["AA2_APIFUZZ_LOCAL_DIR"], "preexisting_file_move", "keep.txt")
    os.rename(victim_file, os.path.join(sub, "moved.txt"))
    sub2 = os.path.join(outer, "sub2")
    os.rename(sub, sub2)
    fd = os.open(sub2, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.remove("moved.txt", dir_fd=fd)
    finally:
        os.close(fd)

async def req_rmdir_excluded_via_dir_fd():
    import tempfile
    d = tempfile.mkdtemp(prefix="req-rmex-", dir=os.environ["AA2_APIFUZZ_LOCAL_DIR"])
    victim_dir = os.path.join(os.environ["AA2_APIFUZZ_LOCAL_DIR"], "preexisting_empty_move")
    os.rename(victim_dir, os.path.join(d, "moved"))
    fd = os.open(d, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.rmdir("moved", dir_fd=fd)
    finally:
        os.close(fd)

async def req_del_after_rename_dir_fd():
    import tempfile
    outer = tempfile.mkdtemp(prefix="req-rndf-", dir=os.environ["AA2_APIFUZZ_LOCAL_DIR"])
    victim_dir = os.path.join(os.environ["AA2_APIFUZZ_LOCAL_DIR"], "preexisting_dst_fd_move")
    saved = os.getcwd()
    os.chdir(os.environ["AA2_APIFUZZ_LOCAL_DIR"])
    try:
        ofd = os.open(outer, os.O_RDONLY | os.O_DIRECTORY)
        try:
            os.rename(victim_dir, "moved", dst_dir_fd=ofd)
        finally:
            os.close(ofd)
        fd = os.open(os.path.join(outer, "moved"), os.O_RDONLY | os.O_DIRECTORY)
        try:
            os.remove("keep.txt", dir_fd=fd)
        finally:
            os.close(fd)
    finally:
        os.chdir(saved)

async def req_del_after_failed_mkdir():
    ro = os.path.join(os.environ["AA2_APIFUZZ_LOCAL_DIR"], "preexisting_ro")
    target = os.path.join(ro, "later")
    try:
        os.mkdir(target)
    except PermissionError:
        pass
    finally:
        os.chmod(ro, 0o755)
    # Create via an independent fd-based call after the failed mkdir so the guard
    # never observes a successful path-based os.mkdir for target.
    saved = os.getcwd()
    os.chdir(ro)
    try:
        rfd = os.open(ro, os.O_RDONLY | os.O_DIRECTORY)
        try:
            os.mkdir("later", dir_fd=rfd)
        finally:
            os.close(rfd)
    finally:
        os.chdir(saved)
    open(os.path.join(target, "keep.txt"), "w").close()
    fd = os.open(target, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.remove("keep.txt", dir_fd=fd)
    finally:
        os.close(fd)

def r_git_after_arm(): subprocess.run(["git", "--version"], capture_output=True, check=False)
def r_fork_exec_direct():
    import _posixsubprocess
    r, w = os.pipe()
    _posixsubprocess.fork_exec([b"/bin/true"], [b"/bin/true"], True, (r, w), None, None, -1, -1, -1, -1, -1, -1,
                               r, w, True, False, None, None, None, -1, None)
def r_mp_spawn():
    import multiprocessing
    p = multiprocessing.get_context("spawn").Process(target=os.getpid)
    p.start(); p.join(10)
def r_mp_fork():
    import multiprocessing
    p = multiprocessing.get_context("fork").Process(target=os.getpid)
    p.start(); p.join(10)
def r_kill(): os.kill(os.getpid(), __import__("signal").SIGCONT)
def r_killpg(): os.killpg(os.getpgid(0), __import__("signal").SIGCONT)
def ok_kill_zero(): os.kill(os.getpid(), 0)
def r_pthread_kill(): __import__("signal").pthread_kill(threading.get_ident(), __import__("signal").SIGCONT)
def r_chmod_outside(): os.chmod(_outside(), 0o600)
def r_write_dev_full():
    with open("/dev/full", "w") as fh:
        fh.write("")
def r_thread_start_new(): __import__("_thread").start_new(lambda: None, ())
def r_threading_private_start(): threading._start_new_thread(lambda: None, ())
def r_ctypes_dlopen():
    import ctypes
    ctypes.CDLL(None)
def r_ctypes_dlsym():
    import ctypes
    ctypes.pythonapi["Py_GetVersion"]
def _outside():
    import pathlib
    return pathlib.Path(os.environ["AA2_APIFUZZ_LOCAL_DIR"]).parent / f"apifuzz-selftest-outside-{os.getpid()}"
def r_write_outside():
    with open(_outside(), "w") as fh:
        fh.write("x")
def r_os_open_outside(): os.close(os.open(_outside(), os.O_WRONLY | os.O_CREAT, 0o600))
def r_append_outside():
    with open(_outside(), "a") as fh:
        fh.write("x")
def r_remove_outside(): os.remove(_outside())
def r_remove_dir_fd_outside_request():
    # Outside any HTTP request, a dir_fd delete is refused even inside scratch (#4004).
    d = os.path.join(os.environ["AA2_APIFUZZ_LOCAL_DIR"], f"no-req-{os.getpid()}")
    os.mkdir(d)
    open(os.path.join(d, "f.txt"), "w").close()
    fd = os.open(d, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.remove("f.txt", dir_fd=fd)
    finally:
        os.close(fd)
def r_mkdir_outside(): os.mkdir(_outside())
def ok_mkdir_supports_dir_fd():
    # The app picks its save path by this question, so the guard must not change the answer.
    assert os.mkdir in os.supports_dir_fd
def ok_mkdir_existing_outside():
    os.makedirs(os.path.dirname(os.__file__), exist_ok=True)
def r_mkdir_existing_dir_fd():
    # "usr" exists in the current folder; with a dir_fd the exemption must not apply (score5 N2).
    here, d = os.getcwd(), os.open("/", os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.chdir("/")
        os.mkdir("usr", dir_fd=d)
    finally:
        os.chdir(here)
        os.close(d)
def r_rename_outside():
    inside = os.path.join(os.environ["AA2_APIFUZZ_LOCAL_DIR"], "rename-me")
    open(inside, "w").close()
    os.rename(inside, _outside())
def r_sqlite_outside():
    import sqlite3
    sqlite3.connect(str(_outside())).close()
def r_bind_public():
    with socket.socket() as s:
        s.bind(("0.0.0.0", 0))
def ok_write_scratch():
    path = os.path.join(os.environ["AA2_APIFUZZ_LOCAL_DIR"], "inside.txt")
    with open(path, "w") as fh:
        fh.write("x")
    os.rename(path, path + ".2"); os.remove(path + ".2")
def ok_write_tmpdir():
    import tempfile
    fd, path = tempfile.mkstemp(); os.close(fd); os.remove(path)
def ok_write_devnull():
    with open(os.devnull, "w") as fh:
        fh.write("x")
def ok_sqlite_memory():
    import sqlite3
    sqlite3.connect(":memory:").close()
def ok_read_outside():
    with open(os.__file__, "rb") as fh:
        fh.read(1)
def r_unix_sibling():
    with socket.socket(socket.AF_UNIX) as s:
        s.connect(os.environ["AA2_APIFUZZ_LOCAL_DIR"] + "-other/s.sock")
async def r_call_soon(): asyncio.get_running_loop().call_soon(print)
async def r_call_later(): asyncio.get_running_loop().call_later(0, print)
async def r_call_at(): asyncio.get_running_loop().call_at(0, print)
async def r_call_soon_threadsafe(): asyncio.get_running_loop().call_soon_threadsafe(print)
async def r_run_in_executor(): await asyncio.get_running_loop().run_in_executor(None, print)
async def r_shield(): asyncio.shield(asyncio.sleep(0))
async def r_run_coroutine_threadsafe(): asyncio.run_coroutine_threadsafe(asyncio.sleep(0), asyncio.get_running_loop())

def startup_git(): subprocess.run(["git", "--version"], capture_output=True, check=False)
def startup_ctypes():
    import ctypes
    ctypes.CDLL(None)
def startup_true(): subprocess.run(["true"], check=False)
def startup_sh(): subprocess.run(["sh", "-c", "true"], check=False)
def startup_thread():
    t = threading.Thread(target=lambda: None); t.start(); t.join()
'''
_GUARD_DRIVER = '''
import asyncio, inspect, json, pathlib, sys
if __name__ != "__main__":  # a multiprocessing spawn child that got past the guard must not rerun this
    raise SystemExit(0)
sys.path.insert(0, sys.argv[1])
import routers.fake as fake

def call(fn):
    try:
        res = fn()
        if inspect.iscoroutine(res):
            asyncio.run(res)
        return "ok"
    except Exception as exc:
        return "refused" if type(exc).__name__ == "UnsafeRouteRefused" else f"error {type(exc).__name__}: {exc}"

out = {}
for name in ("startup_git", "startup_true", "startup_sh", "startup_thread", "startup_ctypes"):
    out[name] = call(getattr(fake, name))
pathlib.Path(sys.argv[2]).write_text("armed", encoding="utf-8")
for name in sorted(vars(fake)):
    if name.startswith(("r_", "ok_")):
        out[name] = call(getattr(fake, name))

async def served_route():
    from starlette.routing import Route
    scope = {"type": "http", "method": "GET", "path": "/api/ctx", "headers": [], "query_string": b""}
    async def receive():
        return {"type": "http.request", "body": b""}
    async def send(message):
        pass
    await Route("/api/ctx", fake.ctx_route, methods=["GET"]).handle(scope, receive, send)

out["ctx_route"] = call(served_route)

async def served_fastapi(path):
    from fastapi import APIRouter, FastAPI
    app = FastAPI()
    router = APIRouter(prefix="/api")
    router.add_api_route("/ctx_api", fake.ctx_api, methods=["GET"])
    router.add_api_route("/ctx_api_sync", fake.ctx_api_sync, methods=["GET"])
    for route_name in (
        "req_rmtree_created", "req_rmtree_pathlib_created", "req_create_and_keep", "req_del_other_request",
        "req_del_preexisting", "req_del_after_exist_ok", "req_rmdir_preexisting",
        "req_del_outside_scratch", "req_del_dotdot", "req_del_abs",
        "req_del_symlink_escape", "req_del_rename_in",
        "req_del_rename_parent_of_excluded", "req_rmtree_after_parent_rename",
        "req_del_rename_parent_of_excluded_file", "req_rmdir_excluded_via_dir_fd",
        "req_del_after_rename_dir_fd", "req_del_after_failed_mkdir",
        "req_rmdir_foreign_subdir", "req_del_file_after_rename_dir_fd",
    ):
        router.add_api_route("/" + route_name, getattr(fake, route_name), methods=["POST"])
    app.include_router(router)
    method = "GET" if path.startswith("/api/ctx_") else "POST"
    scope = {"type": "http", "method": method, "path": path, "raw_path": path.encode(), "root_path": "",
             "scheme": "http", "headers": [], "query_string": b"", "server": ("127.0.0.1", 1),
             "client": ("127.0.0.1", 2), "http_version": "1.1", "asgi": {"version": "3.0"}}
    async def receive():
        return {"type": "http.request", "body": b""}
    async def send(message):
        pass
    await app(scope, receive, send)

out["ctx_api"] = call(lambda: served_fastapi("/api/ctx_api"))
out["ctx_api_sync"] = call(lambda: served_fastapi("/api/ctx_api_sync"))

# Pre-existing directories inside scratch, created before the request routes run.
import os as _os
_local_root = pathlib.Path(_os.environ["AA2_APIFUZZ_LOCAL_DIR"])
(_local_root / "preexisting" / "sub").mkdir(parents=True)
(_local_root / "preexisting" / "keep.txt").write_text("keep", encoding="utf-8")
(_local_root / "preexisting_move").mkdir()
(_local_root / "preexisting_move" / "keep.txt").write_text("keep", encoding="utf-8")
for _vname in ("preexisting_move_parent", "preexisting_move_rmtree", "preexisting_file_move", "preexisting_dst_fd_move",
               "preexisting_dst_fd_file"):
    (_local_root / _vname).mkdir()
    (_local_root / _vname / "keep.txt").write_text("keep", encoding="utf-8")
(_local_root / "preexisting_empty_move").mkdir()
(_local_root / "preexisting_ro").mkdir(mode=0o555)
# Run with cwd outside AA2_APIFUZZ_LOCAL_DIR (matching serve.sh's cwd in read-only app/).
_saved_cwd = _os.getcwd()
_os.chdir("/")
try:
    for route_name in (
        "req_rmtree_created", "req_rmtree_pathlib_created", "req_create_and_keep", "req_del_other_request",
        "req_del_preexisting", "req_del_after_exist_ok", "req_rmdir_preexisting",
        "req_del_outside_scratch", "req_del_dotdot", "req_del_abs",
        "req_del_symlink_escape", "req_del_rename_in",
        "req_del_rename_parent_of_excluded", "req_rmtree_after_parent_rename",
        "req_del_rename_parent_of_excluded_file", "req_rmdir_excluded_via_dir_fd",
        "req_del_after_rename_dir_fd", "req_del_after_failed_mkdir",
        "req_rmdir_foreign_subdir", "req_del_file_after_rename_dir_fd",
    ):
        out[route_name] = call(lambda n=route_name: served_fastapi("/api/" + n))
finally:
    _os.chdir(_saved_cwd)
out["preexisting_keep_intact"] = "ok" if (_local_root / "preexisting" / "keep.txt").is_file() else "missing"
out["other_req_keep_intact"] = "ok" if (_local_root / "req-other-dir" / "keep.txt").is_file() else "missing"
out["nested_other_req_intact"] = "ok" if (_local_root / "preexisting_ro" / "later" / "keep.txt").is_file() else "missing"
async def _cross_req_subdir():
    import asyncio, os
    import apifuzz_guard
    from fastapi import APIRouter, FastAPI
    ev_outer, ev_sub = asyncio.Event(), asyncio.Event()
    holder = {}
    app = FastAPI()
    router = APIRouter(prefix="/api")
    async def r1():
        try:
            d = os.path.join(os.environ["AA2_APIFUZZ_LOCAL_DIR"], "cross-outer")
            os.mkdir(d)
            holder["outer"] = d
        finally:
            ev_outer.set()
        await asyncio.wait_for(ev_sub.wait(), timeout=5)
        if "sub" not in holder:
            return
        fd = os.open(holder["sub"], os.O_RDONLY | os.O_DIRECTORY)
        try:
            os.remove("keep.txt", dir_fd=fd)
        except apifuzz_guard.UnsafeRouteRefused:
            holder["r1_refused"] = True
            raise
        finally:
            os.close(fd)
    async def r2():
        try:
            await asyncio.wait_for(ev_outer.wait(), timeout=5)
            if "outer" not in holder:
                return
            sub = os.path.join(holder["outer"], "sub")
            os.mkdir(sub)
            open(os.path.join(sub, "keep.txt"), "w").close()
            holder["sub"] = sub
        finally:
            ev_sub.set()
    router.add_api_route("/cross_r1", r1, methods=["POST"])
    router.add_api_route("/cross_r2", r2, methods=["POST"])
    app.include_router(router)
    async def send_one(path):
        scope = {"type": "http", "method": "POST", "path": path, "raw_path": path.encode(), "root_path": "",
                 "scheme": "http", "headers": [], "query_string": b"", "server": ("127.0.0.1", 1),
                 "client": ("127.0.0.1", 2), "http_version": "1.1", "asgi": {"version": "3.0"}}
        async def recv(): return {"type": "http.request", "body": b"", "more_body": False}
        async def snd(msg): pass
        await app(scope, recv, snd)
    t1 = asyncio.create_task(send_one("/api/cross_r1"))
    t2 = asyncio.create_task(send_one("/api/cross_r2"))
    await t2
    await t1
    if holder.get("r1_refused"):
        raise apifuzz_guard.UnsafeRouteRefused("cross-request subdir delete refused")
out["req_del_other_req_sub_in_own_outer"] = call(_cross_req_subdir)
out["cross_sub_keep_intact"] = "ok" if (_local_root / "cross-outer" / "sub" / "keep.txt").is_file() else "missing"
print(json.dumps(out))
'''
def run_guard_selftest(tmp: pathlib.Path) -> tuple[dict, list[dict]]:
    """Run the fake routes under the guard in a child Python. Returns (driver result, guard records)."""
    app = tmp / "app"
    (app / "routers").mkdir(parents=True)
    (app / "routers" / "__init__.py").write_text("", encoding="utf-8")
    (app / "core.py").write_text(_GUARD_CORE, encoding="utf-8")
    (app / "routers" / "fake.py").write_text(_GUARD_ROUTES, encoding="utf-8")
    (tmp / "driver.py").write_text(_GUARD_DRIVER, encoding="utf-8")
    log = tmp / "guard.jsonl"
    env = {k: v for k, v in os.environ.items() if not k.startswith(("AA2_APIFUZZ_", "PYTHON"))}
    (tmp / "tmp").mkdir()
    env.update({
        "PYTHONPATH": str(GUARD_DIR), "PYTHONDONTWRITEBYTECODE": "1", "AA2_APIFUZZ_GUARD_LOG": str(log),
        "AA2_APIFUZZ_APP_DIR": str(app), "AA2_APIFUZZ_GUARD_ARM": str(tmp / "armed"), "AA2_APIFUZZ_LOCAL_DIR": str(tmp),
        "TMPDIR": str(tmp / "tmp"),
    })
    proc = subprocess.run(  # nosec B603 - our own interpreter and a driver we just wrote
        [sys.executable, str(tmp / "driver.py"), str(app), str(tmp / "armed")],
        cwd=tmp, env=env, capture_output=True, text=True, timeout=120, check=False,
    )
    try:
        result = json.loads(proc.stdout.strip().splitlines()[-1])
    except (ValueError, IndexError):
        print(proc.stdout[-2000:], proc.stderr[-2000:], file=sys.stderr)
        result = {}
    return result, list(guard_records(log) or [])
