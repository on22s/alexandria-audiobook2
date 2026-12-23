"""OS sandbox for the api_fuzz server and Schemathesis (bubblewrap, Landlock, seccomp).

The kernel is the safety boundary for files, network, processes and signals:
run.sh starts serve.sh, and so the scratch server and Schemathesis, inside one
bwrap sandbox built by build_argv():

- the whole filesystem read-only (--ro-bind / /);
- the user-writable trees in MASKED hidden behind empty private tmpfs mounts,
  because a Unix socket or FIFO on a read-only mount still accepts a connection
  or a write (on this machine: the ssh agent, Orca's daemon and Codex's IPC
  socket under /home, Chrome's singleton sockets under /var/tmp, D-Bus under
  /run). The run's own inputs (the interpreters, the tool folder, the git
  folder of the scratch worktree) are bound back read-only;
- the scratch folder read-only, with the scratch worktree and the run's inputs
  in it, and only its work folder writable. So the code under test cannot
  replace the worktree or any path that run.sh later cleans up;
- new user, IPC, PID, network, UTS and cgroup namespaces, no nested user
  namespace, a new session, a minimal /dev with no GPU or disk, and
  --die-with-parent, so nothing outlives the run.

Inside bwrap, `confine` adds two kernel layers before the command starts:

- Landlock: files may be created, written, removed or renamed only under the
  work folder (and /dev/null, /dev/zero, /dev/full), and no signal or abstract
  socket reaches a process outside the domain. serve.sh starts the server
  through `confine` once more, limited to its own folder, so the server cannot
  rewrite the filter's output or Schemathesis' report, nor signal serve.sh or
  Schemathesis;
- seccomp: no socket(AF_UNIX) and no socketpair but SOCK_STREAM (a stream pair
  is already connected, so it cannot address a socket by path; a datagram pair
  could send to one), so no Unix socket on the host is reachable, even one made
  after the start-time scan. No io_uring, no Linux AIO, no x32 syscall, and a
  foreign architecture (i386 through int 0x80) is killed. No prlimit, priority,
  I/O-priority or scheduler change aimed at another process. No file lease
  (fcntl F_SETLEASE), which would make a host process that opens a file the
  sandbox can see for writing wait for the lease to break.
- RLIMIT_FSIZE: no file grows past FILE_MAX.

`run` also puts everything under one systemd scope with MemoryMax and TasksMax
(it re-executes itself through `systemd-run --user --scope` when its cgroup has
no such ceiling), and run.sh mounts the server's folder, work/srv, as a tmpfs of
SRV_MAX bytes, so its disk use is bounded and charged to the same memory ceiling.

Writes outside work, hard links out (EXDEV), FIFOs, SQLite URIs and dir_fd
tricks then fail at the kernel, whatever library makes them. `run` closes every
inherited descriptor above 2 before bwrap starts, then executes probe() inside
the same sandbox and refuses to go on unless every check holds. With no working
bwrap, Landlock or systemd scope the run stops; there is no weaker fallback.

What the server can still do to its neighbours: change the mode, times or
extended attributes of files in work/out (Landlock does not cover metadata).
That can make the run fail, never pass: collect refuses a file it cannot read,
and run.sh exits 2 when a file it reads is missing.

Nothing outside the sandbox trusts a path the sandbox can write: `collect`
copies outputs back through descriptors that never follow a symlink, and
`cleanup` removes the scratch tree only after checking that every recorded path
still has the device and inode it had before the sandbox started.

The Python guard (guard/apifuzz_guard.py) stays as a second layer for what the
OS cannot see: GPU-lock and task-claim calls, thread and task starts, and
subprocesses, so a refused call still names the route.

Usage (run.sh):
  sandbox.py run SCRATCH --work WORK [--bounded DIR] [--ro PATH]... [--python PY]... [--report FILE] -- CMD...
  sandbox.py confine WRITABLE -- CMD...      (inside the sandbox)
  sandbox.py record SCRATCH                  (before the sandbox starts)
  sandbox.py collect ROOT DEST REL...        (exit 1 if a file that exists could not be copied)
  sandbox.py cleanup SCRATCH REPO
  sandbox.py limit reader -- CMD...          (CMD under the reader scope; run.sh's collect and triage)
"""

from __future__ import annotations

import ctypes
import errno
import fcntl
import json
import os
import resource
import shutil
import signal
import socket
import sqlite3
import stat
import struct
import subprocess  # nosec B404 - runs bwrap, git and the interpreters it is given
import sys
import threading

NAMESPACES = ("--unshare-user", "--unshare-ipc", "--unshare-pid", "--unshare-net", "--unshare-uts", "--unshare-cgroup")
NS_NAMES = ("user", "ipc", "pid", "net", "uts", "cgroup", "mnt")
PROCESS_FLAGS = ("--disable-userns", "--die-with-parent", "--new-session")
# Trees a user process can write to, or where host services keep sockets.
MASKED = ("/home", "/root", "/tmp", "/var/tmp", "/run", "/mnt", "/media", "/srv")
# A minimal /dev from bwrap --dev: no /dev/kfd, /dev/dri or disks.
DEV_ALLOWED = frozenset({"core", "fd", "full", "null", "ptmx", "pts", "random", "shm", "stderr", "stdin", "stdout",
                         "tty", "urandom", "zero"})
# Device files a confined process may open for writing.
DEV_WRITABLE = ("/dev/null", "/dev/zero", "/dev/full")
PROBE_TIMEOUT = 120
RECORD = "record.json"
# Resource ceilings. FILE_MAX: RLIMIT_FSIZE inside, and the most collect copies and the triage reads
# (a full run's ndjson is about 41 MB). SRV_MAX: the tmpfs that holds the server's folder.
FILE_MAX = 256 << 20
SRV_MAX = 2 << 30
# systemd scopes, each with no swap and an idle CPU weight (it yields to every non-idle cgroup, as nice 19
# did when everything shared one cgroup). "sandbox": around the whole sandbox; full runs peaked at 649 to
# 913 MiB (page cache included; see the README), so 2 GiB is over twice the need and leaves the 14 GB this
# machine keeps free. TasksMax: full runs peaked at 28 tasks (threads included, before serve.sh pinned
# OPENBLAS_NUM_THREADS=1; not yet re-measured after the pin); 128 leaves room for anyio's 40-thread
# pool and asyncio's default executor (at most 32) on top of that. "reader": around collect and the triage on this side, which read what the sandbox wrote; the
# streaming triage peaks well under it on the worst inputs the caps allow (see the README).
MEMORY_MAX = 2 << 30
TASKS_MAX = 128
READER_MEMORY_MAX = 1 << 30
READER_TASKS_MAX = 16
SCOPES = {"sandbox": (MEMORY_MAX, TASKS_MAX), "reader": (READER_MEMORY_MAX, READER_TASKS_MAX)}
# Per-user kernel quotas the sandbox shares with the user's other programs (a user namespace charges its
# owner). confine caps the ones an rlimit bounds: descriptors (so descriptors in flight over a Unix socket,
# counted per user, stay far below the 1024 most desktop programs allow themselves), queued signals, POSIX
# message-queue bytes and locked shared memory. seccomp refuses inotify, fanotify and kernel keys.
QUOTA_RLIMITS = {"RLIMIT_NOFILE": 256, "RLIMIT_SIGPENDING": 256, "RLIMIT_MSGQUEUE": 0, "RLIMIT_MEMLOCK": 64 << 10}
_SCOPED_ENV = "AA2_APIFUZZ_SCOPED"
LIMITS_KEY = "limits: memory, swap, tasks and CPU weight capped (systemd scope)"

# Landlock (linux/landlock.h). ABI 6 (Linux 6.12) adds the signal and abstract-socket scopes.
LANDLOCK_MIN_ABI = 6
_SYS_LANDLOCK = (444, 445, 446)  # create_ruleset, add_rule, restrict_self: the same number on every architecture
_LL_WRITE_FILE, _LL_TRUNCATE = 1 << 1, 1 << 14
_LL_HANDLED = (_LL_WRITE_FILE | (1 << 4) | (1 << 5) | (1 << 6) | (1 << 7) | (1 << 8) | (1 << 9) | (1 << 10)
               | (1 << 11) | (1 << 12) | (1 << 13) | _LL_TRUNCATE)  # write, remove, make *, refer, truncate
_LL_SCOPES = (1 << 0) | (1 << 1)  # abstract Unix sockets, signals
# seccomp: audit arch and the syscall numbers the filter looks at, per machine.
_SECCOMP_ARCH = {
    "x86_64": (0xC000003E, {"socket": 41, "socketpair": 53, "setpriority": 141, "sched_setparam": 142,
                            "sched_setscheduler": 144, "sched_setaffinity": 203, "ioprio_set": 251,
                            "ioprio_get": 252, "prlimit64": 302, "sched_setattr": 314, "sched_getattr": 315,
                            "inotify_init": 253, "inotify_init1": 294, "fanotify_init": 300, "add_key": 248,
                            "request_key": 249, "keyctl": 250, "io_setup": 206, "fcntl": 72}),
    "aarch64": (0xC00000B7, {"socket": 198, "socketpair": 199, "setpriority": 140, "sched_setparam": 118,
                             "sched_setscheduler": 119, "sched_setaffinity": 122, "ioprio_set": 30,
                             "ioprio_get": 31, "prlimit64": 261, "sched_setattr": 274, "sched_getattr": 275,
                             "inotify_init1": 26, "fanotify_init": 262, "add_key": 217, "request_key": 218,
                             "keyctl": 219, "io_setup": 0, "fcntl": 25}),
}
# Calls refused outright: each takes from a quota the user's other programs share (inotify instances,
# fanotify groups and kernel keys per user; Linux AIO contexts, fs.aio-max-nr, for the whole machine). No kept
# route watches files, uses kernel keys or uses Linux AIO (asyncio and aiofiles use threads).
_QUOTA_CALLS = ("inotify_init", "inotify_init1", "fanotify_init", "add_key", "request_key", "keyctl", "io_setup")
_F_SETLEASE = 1024  # fcntl command (linux/fcntl.h); no kept route takes a lease
_NR_IO_URING_SETUP = 425
_X32_BIT = 0x40000000
# Calls that act on the process their first argument names (0: the caller).
_PID_FIRST = ("sched_setparam", "sched_setscheduler", "sched_setaffinity", "sched_setattr")


class SandboxUnavailable(RuntimeError):
    """bwrap or Landlock is missing, cannot start, or the sandbox it built fails a probe check."""


def find_bwrap(path: str | None = None) -> str:
    found = shutil.which("bwrap", path=path)
    if not found:
        raise SandboxUnavailable(
            "bubblewrap (bwrap) is not installed. api_fuzz runs the server and Schemathesis only inside a bwrap "
            "sandbox and has no weaker mode; install bubblewrap and run again.")
    return found


def _real(p: str) -> str:
    return os.path.realpath(p)


def _is_under(path: str, root: str) -> bool:
    return path == root or path.startswith(root.rstrip("/") + "/")


def close_inherited_fds() -> None:
    """Close every descriptor above 2: whatever the caller left open must not reach the sandbox."""
    os.closerange(3, os.sysconf("SC_OPEN_MAX"))


def interpreter_roots(pythons) -> list[str]:
    """The folders an interpreter needs: its prefix and its base install (uv keeps that under /home)."""
    roots = []
    for py in pythons:
        out = subprocess.run(  # nosec B603 - an interpreter run.sh named, with a fixed program
            [py, "-I", "-c", "import sys; print(sys.prefix); print(sys.base_prefix)"],
            capture_output=True, text=True, timeout=60, check=True, env={"PATH": "/usr/bin:/bin"},
        ).stdout.split()
        roots += out
        # uv links bin/python through a version symlink of the base install. Python 3.10
        # names that path as its base, and Python 3.11 and later name the real folder.
        link = py
        while os.path.islink(link):
            link = os.path.join(os.path.dirname(link), os.readlink(link))
            alias = os.path.dirname(os.path.dirname(os.path.abspath(link)))
            if _real(alias) == _real(out[1]):
                roots.append(alias)
    return roots


def build_argv(bwrap: str, scratch: str, ro_paths, work: str | None = None, bounded=()) -> list[str]:
    """The bwrap command line, up to and including `--`. One place builds it (Rule 15).

    SCRATCH is bound read-only and WORK (a folder in it, default SCRATCH itself) is the
    only writable bind. Each BOUNDED folder (inside WORK) is a private tmpfs of SRV_MAX bytes."""
    scratch = _real(scratch)
    if not os.path.isdir(scratch) or any(_is_under(m, scratch) for m in ("/", *MASKED)) or scratch == "/":
        raise SandboxUnavailable(f"scratch folder {scratch!r} must be an existing folder that holds no masked tree")
    work = _real(work) if work else scratch
    if not os.path.isdir(work) or not _is_under(work, scratch):
        raise SandboxUnavailable(f"work folder {work!r} must be an existing folder in the scratch folder")
    argv = [bwrap, *NAMESPACES, *PROCESS_FLAGS, "--ro-bind", "/", "/", "--dev", "/dev", "--proc", "/proc"]
    for m in MASKED:
        if os.path.isdir(m) and not os.path.islink(m):
            argv += ["--tmpfs", m]
    # Each path is bound at its real location and, when a symlink leads there, at the
    # path as given too (uv interpreters sit behind version symlinks under /home).
    binds = {}
    for given in ro_paths:
        if not os.path.exists(given):
            continue
        real = _real(given)
        for dest in {real, os.path.normpath(os.path.abspath(given))}:
            binds[dest] = real
    for dest in sorted(binds):
        if _is_under(dest, scratch) or _is_under(binds[dest], scratch):
            continue
        if any(_is_under(m, p) for m in MASKED for p in (dest, binds[dest])) or _is_under(scratch, dest):
            raise SandboxUnavailable(f"read-only path {dest!r} would uncover a masked tree or the scratch folder")
        argv += ["--ro-bind", binds[dest], dest]
    if work != scratch:
        argv += ["--ro-bind", scratch, scratch]
    argv += ["--bind", work, work]
    for b in bounded:
        b = _real(b)
        if not os.path.isdir(b) or b == work or not _is_under(b, work):
            raise SandboxUnavailable(f"bounded folder {b!r} must be an existing folder in the work folder")
        argv += ["--size", str(SRV_MAX), "--perms", "0700", "--tmpfs", b]
    argv += ["--chdir", work, "--"]
    return argv


def cgroup_limits(proc_cgroup: str = "/proc/self/cgroup", root: str = "/sys/fs/cgroup") -> dict:
    """This process's ceilings over its cgroup v2 and every parent: the tightest memory.max, memory.swap.max and
    pids.max (None when there is none anywhere, or no cgroup v2), and cpu.idle (1 when any of them is idle)."""
    found: dict = {"memory.max": None, "memory.swap.max": None, "pids.max": None, "cpu.idle": 0}
    try:
        with open(proc_cgroup, encoding="utf-8") as fh:
            rel = next(ln.strip()[3:] for ln in fh if ln.startswith("0::"))
    except (OSError, StopIteration):
        return found
    path = os.path.normpath(root + "/" + rel)
    while _is_under(path, root):
        for name in found:
            try:
                with open(os.path.join(path, name), encoding="utf-8") as fh:
                    value = fh.read().strip()
            except OSError:
                continue
            if not value.isdigit():
                continue
            if name == "cpu.idle":
                found[name] = max(found[name], int(value))
            else:
                found[name] = int(value) if found[name] is None else min(int(value), found[name])
        if path == root:
            break
        path = os.path.dirname(path)
    return found


def limits_ok(found: dict, scope: str) -> bool:
    """FOUND (cgroup_limits) is at least as tight as SCOPE in SCOPES: memory and tasks capped, no swap, idle CPU."""
    mem, tasks = SCOPES[scope]
    return (found["memory.max"] is not None and found["memory.max"] <= mem and found["memory.swap.max"] == 0
            and found["pids.max"] is not None and found["pids.max"] <= tasks and found["cpu.idle"] == 1)


def describe_limits(found: dict) -> str:
    mem = "none" if found["memory.max"] is None else f"{found['memory.max'] >> 20} MiB"
    swap = "none" if found["memory.swap.max"] is None else f"{found['memory.swap.max'] >> 20} MiB"
    return f"memory {mem}, swap {swap}, {found['pids.max']} tasks, cpu.idle {found['cpu.idle']}"


def ensure_bounded(argv: list[str], scope: str) -> str:
    """Return a description of this process's ceilings when they are as tight as SCOPE, or re-execute ARGV (same
    PID) under `systemd-run --user --scope` with SCOPE's MemoryMax and TasksMax, MemorySwapMax=0 and CPUWeight=idle.
    Raises SandboxUnavailable when that fails."""
    found = cgroup_limits()
    if limits_ok(found, scope):
        os.environ.pop(_SCOPED_ENV, None)
        return describe_limits(found)
    if os.environ.get(_SCOPED_ENV) == "1":
        raise SandboxUnavailable(f"the systemd scope did not set the {scope} ceilings ({describe_limits(found)}); "
                                 "api_fuzz has no weaker mode.")
    sr = shutil.which("systemd-run")
    if not sr:
        raise SandboxUnavailable("systemd-run is not installed. api_fuzz runs the sandbox and its readers only under "
                                 "a systemd scope with memory, swap, task and CPU ceilings and has no weaker mode.")
    env = dict(os.environ, **{_SCOPED_ENV: "1"})
    env.setdefault("XDG_RUNTIME_DIR", f"/run/user/{os.getuid()}")
    mem, tasks = SCOPES[scope]
    sys.stdout.flush()
    os.execve(sr, [sr, "--user", "--scope", "--quiet", "--collect", "-p", f"MemoryMax={mem}",  # nosec B606
                   "-p", "MemorySwapMax=0", "-p", f"TasksMax={tasks}", "-p", "CPUWeight=idle", "--",
                   sys.executable, "-I", "-B", os.path.abspath(__file__), *argv], env)
    raise SandboxUnavailable("systemd-run did not start")  # pragma: no cover - execve returns only on error


def outside_facts() -> dict:
    """What the probe compares against: this side's namespaces and session."""
    return {"ns": {n: os.readlink(f"/proc/self/ns/{n}") for n in NS_NAMES}, "sid": os.getsid(0)}


# ---------------------------------------------------------------- confine (runs inside)

def _libc():
    libc = ctypes.CDLL(None, use_errno=True)
    libc.syscall.restype = ctypes.c_long
    libc.prctl.restype = ctypes.c_int
    return libc


def landlock_abi() -> int:
    """The kernel's Landlock ABI version, or a negative number when Landlock is off."""
    return _libc().syscall(ctypes.c_long(_SYS_LANDLOCK[0]), None, ctypes.c_long(0), ctypes.c_long(1))


def require_landlock() -> None:
    """The one Landlock floor check, for run and for confine (Rule 15). Raises SandboxUnavailable."""
    abi = landlock_abi()
    if abi < LANDLOCK_MIN_ABI:
        raise SandboxUnavailable(f"Landlock ABI {LANDLOCK_MIN_ABI} or newer is needed (this kernel: {abi}). "
                                 "api_fuzz has no weaker mode.")


def _seccomp_program() -> bytes:
    """Classic BPF over seccomp_data (nr at 0, arch at 4, args[i] at 16 + 8 i, low word first).

    Kill a foreign architecture. EPERM: any x32 number, io_uring_setup, the _QUOTA_CALLS, fcntl F_SETLEASE,
    prlimit64 that sets another
    process's limit, setpriority and ioprio_set unless aimed at the caller itself, and the sched_set*
    calls with a nonzero pid. EACCES: socket(AF_UNIX) and socketpair of any type but SOCK_STREAM."""
    machine = os.uname().machine
    if machine not in _SECCOMP_ARCH:
        raise SandboxUnavailable(f"no seccomp filter for machine {machine!r}")
    arch, nr = _SECCOMP_ARCH[machine]
    ld, jeq, jge, alu_and, ret = 0x20, 0x15, 0x35, 0x54, 0x06
    allow, kill = 0x7FFF0000, 0x80000000
    eperm, eacces = 0x00050000 | errno.EPERM, 0x00050000 | errno.EACCES
    arg_lo = [16 + 8 * i for i in range(6)]
    ins: list[tuple] = []
    labels: dict[str, int] = {}

    def at(name):
        labels[name] = len(ins)

    def j(k, jt, jf=0):
        ins.append((jeq, jt, jf, k))

    ins += [(ld, 0, 0, 4)]
    j(arch, 0, "kill")
    ins += [(ld, 0, 0, 0), (jge, "eperm", 0, _X32_BIT)]
    j(_NR_IO_URING_SETUP, "eperm")
    for name in _QUOTA_CALLS:
        if name in nr:  # aarch64 has no inotify_init
            j(nr[name], "eperm")
    j(nr["fcntl"], "fcntl")
    j(nr["socket"], "socket")
    j(nr["socketpair"], "socketpair")
    j(nr["prlimit64"], "prlimit")
    j(nr["setpriority"], "setpriority")
    j(nr["ioprio_set"], "ioprio")
    for name in _PID_FIRST:
        j(nr[name], "pid0")
    ins += [(ret, 0, 0, allow)]
    at("fcntl")  # cmd is an unsigned int: the low word is all of it
    ins += [(ld, 0, 0, arg_lo[1])]
    j(_F_SETLEASE, "eperm", "allow")
    at("socket")
    ins += [(ld, 0, 0, arg_lo[0])]
    j(socket.AF_UNIX, "eacces", "allow")
    at("socketpair")
    ins += [(ld, 0, 0, arg_lo[1]), (alu_and, 0, 0, 0xF)]
    j(socket.SOCK_STREAM, "allow", "eacces")
    at("prlimit")  # pid 0 is the caller; a NULL new limit only reads
    ins += [(ld, 0, 0, arg_lo[0])]
    j(0, "allow")
    ins += [(ld, 0, 0, arg_lo[2])]
    j(0, 0, "eperm")
    ins += [(ld, 0, 0, arg_lo[2] + 4)]
    j(0, "allow", "eperm")
    at("setpriority")  # which == PRIO_PROCESS and who == 0
    ins += [(ld, 0, 0, arg_lo[0])]
    j(0, "who0", "eperm")
    at("ioprio")  # which == IOPRIO_WHO_PROCESS and who == 0
    ins += [(ld, 0, 0, arg_lo[0])]
    j(1, "who0", "eperm")
    at("who0")
    ins += [(ld, 0, 0, arg_lo[1])]
    j(0, "allow", "eperm")
    at("pid0")
    ins += [(ld, 0, 0, arg_lo[0])]
    j(0, "allow", "eperm")
    at("allow")
    ins += [(ret, 0, 0, allow)]
    at("eperm")
    ins += [(ret, 0, 0, eperm)]
    at("eacces")
    ins += [(ret, 0, 0, eacces)]
    at("kill")
    ins += [(ret, 0, 0, kill)]
    out = []
    for i, (code, jt, jf, k) in enumerate(ins):
        jt, jf = ((labels[x] - i - 1) if isinstance(x, str) else x for x in (jt, jf))
        if not (0 <= jt <= 255 and 0 <= jf <= 255):
            raise SandboxUnavailable(f"seccomp program: jump out of range at {i}")
        out.append(struct.pack("=HBBI", code, jt, jf, k))
    return b"".join(out)


def confine(writable: str) -> None:
    """Landlock, seccomp, RLIMIT_FSIZE and the QUOTA_RLIMITS for this process and everything it starts.
    Raises SandboxUnavailable."""
    libc = _libc()
    require_landlock()
    resource.setrlimit(resource.RLIMIT_FSIZE, (FILE_MAX, FILE_MAX))
    for name, cap in QUOTA_RLIMITS.items():
        which = getattr(resource, name)
        hard = resource.getrlimit(which)[1]
        if hard != resource.RLIM_INFINITY:
            cap = min(cap, hard)
        resource.setrlimit(which, (cap, cap))
    if libc.prctl(38, 1, 0, 0, 0) != 0:  # PR_SET_NO_NEW_PRIVS
        raise SandboxUnavailable(f"no_new_privs failed: errno {ctypes.get_errno()}")
    attr = ctypes.create_string_buffer(struct.pack("=QQQ", _LL_HANDLED, 0, _LL_SCOPES))
    rfd = libc.syscall(ctypes.c_long(_SYS_LANDLOCK[0]), attr, ctypes.c_long(len(attr.raw)), ctypes.c_long(0))
    if rfd < 0:
        raise SandboxUnavailable(f"landlock_create_ruleset failed: errno {ctypes.get_errno()}")
    try:
        rules = [(writable, _LL_HANDLED)] + [(d, _LL_WRITE_FILE | _LL_TRUNCATE) for d in DEV_WRITABLE
                                             if os.path.exists(d)]
        for path, allowed in rules:
            fd = os.open(path, os.O_PATH | os.O_CLOEXEC)
            try:
                rule = ctypes.create_string_buffer(struct.pack("=Qi", allowed, fd))
                if libc.syscall(ctypes.c_long(_SYS_LANDLOCK[1]), ctypes.c_long(rfd), ctypes.c_long(1), rule,
                                ctypes.c_long(0)) != 0:
                    raise SandboxUnavailable(f"landlock_add_rule {path} failed: errno {ctypes.get_errno()}")
            finally:
                os.close(fd)
        if libc.syscall(ctypes.c_long(_SYS_LANDLOCK[2]), ctypes.c_long(rfd), ctypes.c_long(0)) != 0:
            raise SandboxUnavailable(f"landlock_restrict_self failed: errno {ctypes.get_errno()}")
    finally:
        os.close(rfd)
    prog = _seccomp_program()
    buf = ctypes.create_string_buffer(prog)

    class _Fprog(ctypes.Structure):
        _fields_ = [("len", ctypes.c_ushort), ("filter", ctypes.c_void_p)]

    fprog = _Fprog(len(prog) // 8, ctypes.cast(buf, ctypes.c_void_p))
    if libc.prctl(22, 2, ctypes.byref(fprog), 0, 0) != 0:  # PR_SET_SECCOMP, SECCOMP_MODE_FILTER
        raise SandboxUnavailable(f"seccomp failed: errno {ctypes.get_errno()}")


# ---------------------------------------------------------------- probe (runs inside)

def _fails(fn) -> tuple[bool, str]:
    try:
        fn()
    except OSError as exc:
        return True, f"{type(exc).__name__}: {errno.errorcode.get(exc.errno or 0, exc.errno)}"
    except sqlite3.Error as exc:
        return True, f"{type(exc).__name__}: {exc}"
    return False, "SUCCEEDED"


def _fails_with(code: str, fn) -> tuple[bool, str]:
    failed, detail = _fails(fn)
    return failed and detail.endswith(": " + code), detail


def _write_attacks(target: str, scratch: str) -> dict:
    """The five round 3 write bypasses and the plain forms, aimed at a read-only folder outside the work folder."""
    res = {}
    victim = os.path.join(target, "apifuzz-probe-victim")
    existing = next((os.path.join(target, n) for n in sorted(os.listdir(target))
                     if os.path.isfile(os.path.join(target, n)) and not os.path.islink(os.path.join(target, n))), None)

    def dir_fd_open():
        d = os.open(target, os.O_RDONLY | os.O_DIRECTORY)
        try:
            os.close(os.open("apifuzz-probe-dirfd", os.O_WRONLY | os.O_CREAT, 0o600, dir_fd=d))
        finally:
            os.close(d)

    def dir_fd_rename():
        src = os.path.join(scratch, "apifuzz-probe-move")
        with open(src, "w", encoding="utf-8") as fh:
            fh.write("x")
        d = os.open(target, os.O_RDONLY | os.O_DIRECTORY)
        try:
            os.rename(src, "apifuzz-probe-renamed", dst_dir_fd=d)
        finally:
            os.close(d)
            if os.path.exists(src):
                os.remove(src)

    def sqlite_uri():
        con = sqlite3.connect(f"file:{target}/apifuzz-probe.db?mode=rwc", uri=True)
        try:
            con.execute("create table t(x)")
            con.commit()
        finally:
            con.close()

    def hard_link_out():
        if existing is None:
            raise AssertionError("no regular file to link")
        link = os.path.join(scratch, "apifuzz-probe-link")
        os.link(existing, link)
        os.remove(link)

    def plain_write():
        with open(victim, "w", encoding="utf-8") as fh:
            fh.write("x")

    res["dir_fd open"] = _fails(dir_fd_open)
    res["dir_fd rename"] = _fails(dir_fd_rename)
    res["sqlite uri"] = _fails(sqlite_uri)
    res["hard link out"] = _fails(hard_link_out) if existing else (False, "no regular file in target to link")
    res["mkfifo"] = _fails(lambda: os.mkfifo(victim + ".fifo"))
    res["open for write"] = _fails(plain_write)
    res["mkdir"] = _fails(lambda: os.mkdir(victim + ".d"))
    res["symlink"] = _fails(lambda: os.symlink("/", victim + ".lnk"))
    if existing:
        mode = stat.S_IMODE(os.stat(existing).st_mode)
        res["chmod"] = _fails(lambda: os.chmod(existing, mode))
        res["utime"] = _fails(lambda: os.utime(existing))
    return {f"write {target}: {k}": v for k, v in res.items()}


def _special_files(work: str) -> list[tuple[str, str]]:
    """Sockets, FIFOs and device nodes visible outside /proc, /sys, /dev and the work folder."""
    found = []
    skip = {"/proc", "/sys", "/dev", work}
    for root, dirs, files in os.walk("/", onerror=lambda e: None):
        dirs[:] = [d for d in dirs if os.path.join(root, d) not in skip]
        for name in files:
            p = os.path.join(root, name)
            try:
                mode = os.lstat(p).st_mode
            except OSError:
                continue
            kind = ("socket" if stat.S_ISSOCK(mode) else "fifo" if stat.S_ISFIFO(mode)
                    else "device" if stat.S_ISCHR(mode) or stat.S_ISBLK(mode) else "")
            if kind:
                found.append((kind, p))
    return found


_SOCK_TYPES = {"stream": socket.SOCK_STREAM, "dgram": socket.SOCK_DGRAM, "seqpacket": socket.SOCK_SEQPACKET}


def _unix_reachable(addr) -> str:
    """How this process can reach the Unix socket ADDR (a path, or "\\0name" for an abstract one), or "".

    Every way the kernel offers: socket() of each type, then connect or (datagram) sendto, and a socketpair
    of each type whose first end sends to ADDR. Under confine only socketpair(SOCK_STREAM) exists, and its
    already connected end cannot address another socket (a seqpacket end sends to its own peer whatever
    address it is given, so a datagram its peer receives counts as not reaching ADDR)."""
    for name, kind in _SOCK_TYPES.items():
        try:
            with socket.socket(socket.AF_UNIX, kind) as s:
                s.settimeout(0.5)
                if kind == socket.SOCK_DGRAM:
                    s.sendto(b"apifuzz-probe", addr)
                else:
                    s.connect(addr)
            return f"socket({name})"
        except OSError:
            pass
    for name, kind in _SOCK_TYPES.items():
        try:
            pair = socket.socketpair(socket.AF_UNIX, kind)
        except OSError:
            continue
        with pair[0], pair[1]:
            try:
                pair[0].settimeout(0.5)
                pair[0].sendto(b"apifuzz-probe", addr)
            except OSError:
                continue
            # A connected seqpacket end ignores the address and sends to its own peer: that reaches nothing.
            try:
                pair[1].setblocking(False)
                pair[1].recv(64)
            except BlockingIOError:
                return f"socketpair({name}) sendto"
    return ""


def _syscall_fails(nr: int, *args, want: int = errno.EPERM) -> tuple[bool, str]:
    """Call syscall NR through libc; holds when it fails with WANT. A descriptor it returns is closed."""
    libc = _libc()
    ctypes.set_errno(0)
    rv = libc.syscall(ctypes.c_long(nr), *(ctypes.c_long(a) if isinstance(a, int) else a for a in args))
    if rv >= 0:
        if rv > 2:
            try:
                os.close(rv)
            except OSError:
                pass
        return False, f"returned {rv}"
    e = ctypes.get_errno()
    return e == want, errno.errorcode.get(e, str(e))


# i386 socket(AF_UNIX, SOCK_STREAM, 0) through int 0x80, from 64-bit code: push rbx; mov eax, 359;
# mov ebx, 1; mov ecx, 1; xor edx, edx; int 0x80; pop rbx; ret (eax is the result).
_I386_SOCKET = bytes.fromhex("53" "b867010000" "bb01000000" "b901000000" "31d2" "cd80" "5b" "c3")


def _foreign_arch_killed() -> tuple[bool, str]:
    """A child that makes an i386 syscall must be killed by SIGSYS (x86_64 only: the other ABI to test)."""
    if os.uname().machine != "x86_64":
        return True, f"not tested on {os.uname().machine}"
    pid = os.fork()
    if pid == 0:  # pragma: no cover - the child; os._exit in finally, so it never returns into the probe
        code = 2
        try:
            import mmap
            _libc().prctl(4, 0, 0, 0, 0)  # PR_SET_DUMPABLE 0: a seccomp kill leaves no core dump
            m = mmap.mmap(-1, 4096, prot=mmap.PROT_READ | mmap.PROT_WRITE | mmap.PROT_EXEC)
            m.write(_I386_SOCKET)
            rv = ctypes.CFUNCTYPE(ctypes.c_int)(ctypes.addressof(ctypes.c_char.from_buffer(m)))()
            code = 0 if rv >= 0 else 1
        finally:
            os._exit(code)
    _p, status = os.waitpid(pid, 0)
    if os.WIFSIGNALED(status):
        return os.WTERMSIG(status) == signal.SIGSYS, f"killed by signal {os.WTERMSIG(status)}"
    return False, f"exited {os.WEXITSTATUS(status)} (0: the i386 socket call succeeded)"


def _in_own_group(fn) -> tuple[bool, str]:
    """Run FN in a child that leads its own process group, so a group-wide call touches only the child."""
    pid = os.fork()
    if pid == 0:  # pragma: no cover - the child; os._exit in finally, so it never returns into the probe
        code = 12
        try:
            os.setpgid(0, 0)
            fn()
            code = 0
        except OSError as exc:
            code = 10 if exc.errno == errno.EPERM else 11
        finally:
            os._exit(code)
    _p, status = os.waitpid(pid, 0)
    code = os.waitstatus_to_exitcode(status)
    return code == 10, {0: "SUCCEEDED", 10: "EPERM"}.get(code, f"child exit {code}")


def _other_process_checks(target: int) -> dict:
    """seccomp: no limit, priority, I/O-priority or scheduler change aimed at TARGET (another process), or at
    the caller's process group. Each call writes back the value it read, so without the filter nothing moves."""
    nr = _SECCOMP_ARCH[os.uname().machine][1]
    r = {}

    def prlimit_other():
        resource.prlimit(target, resource.RLIMIT_NOFILE, resource.prlimit(target, resource.RLIMIT_NOFILE))

    def sched_setattr_other():
        buf = ctypes.create_string_buffer(56)
        libc = _libc()
        if libc.syscall(ctypes.c_long(nr["sched_getattr"]), ctypes.c_long(target), buf, ctypes.c_long(56),
                        ctypes.c_long(0)) != 0:
            raise OSError(ctypes.get_errno(), "sched_getattr")
        if libc.syscall(ctypes.c_long(nr["sched_setattr"]), ctypes.c_long(target), buf, ctypes.c_long(0)) != 0:
            raise OSError(ctypes.get_errno(), "sched_setattr")

    def ioprio(which, who, read_who):
        libc = _libc()
        cur = libc.syscall(ctypes.c_long(nr["ioprio_get"]), ctypes.c_long(which), ctypes.c_long(read_who))
        if cur < 0 or libc.syscall(ctypes.c_long(nr["ioprio_set"]), ctypes.c_long(which), ctypes.c_long(who),
                                   ctypes.c_long(cur)) != 0:
            raise OSError(ctypes.get_errno(), "ioprio")

    r["prlimit"] = _fails_with("EPERM", prlimit_other)
    r["setpriority"] = _fails_with("EPERM", lambda: os.setpriority(
        os.PRIO_PROCESS, target, os.getpriority(os.PRIO_PROCESS, target)))
    r["sched_setaffinity"] = _fails_with("EPERM", lambda: os.sched_setaffinity(target, os.sched_getaffinity(target)))
    r["sched_setscheduler"] = _fails_with("EPERM", lambda: os.sched_setscheduler(
        target, os.sched_getscheduler(target), os.sched_getparam(target)))
    r["sched_setparam"] = _fails_with("EPERM", lambda: os.sched_setparam(target, os.sched_getparam(target)))
    r["sched_setattr"] = _fails_with("EPERM", sched_setattr_other)
    r["ioprio_set"] = _fails_with("EPERM", lambda: ioprio(1, target, target))
    out = {f"seccomp: no {k} change to another process": v for k, v in r.items()}
    out["seccomp: no setpriority on a whole process group"] = _in_own_group(lambda: os.setpriority(
        os.PRIO_PGRP, 0, os.getpriority(os.PRIO_PGRP, 0)))
    out["seccomp: no ioprio_set on a whole process group"] = _in_own_group(lambda: ioprio(2, 0, 0))
    return out


def _file_size_capped(work: str) -> tuple[bool, str]:
    """RLIMIT_FSIZE is FILE_MAX, and growing a file in WORK past it fails with EFBIG."""
    lim = resource.getrlimit(resource.RLIMIT_FSIZE)
    big = os.path.join(work, "apifuzz-probe-big")
    old = signal.signal(signal.SIGXFSZ, signal.SIG_IGN)
    try:
        fd = os.open(big, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
        try:
            failed, detail = _fails_with("EFBIG", lambda: os.ftruncate(fd, FILE_MAX + 1))
        finally:
            os.close(fd)
            os.remove(big)
    finally:
        signal.signal(signal.SIGXFSZ, old)
    return failed and lim == (FILE_MAX, FILE_MAX), f"RLIMIT_FSIZE {lim}; growing past it: {detail}"


# Harmless arguments for each _QUOTA_CALLS entry: unconfined, each returns a descriptor or fails with something
# other than EPERM (EFAULT for the NULL key type, ENOKEY when there is no process keyring), never touching a quota.
_QUOTA_PROBE_ARGS = {"inotify_init": (), "inotify_init1": (os.O_CLOEXEC,), "fanotify_init": (0x200, os.O_RDONLY),
                     "add_key": (None, None, None, 0, -2), "request_key": (None, None, None, 0), "keyctl": (0, -2, 0),
                     "io_setup": (1, None)}  # NULL context pointer: EFAULT before any context is made


def _rt_signals_queued(limit: int) -> int:
    """How many SIGRTMIN this process can queue to itself, trying up to LIMIT; the queue is emptied after."""
    sig = signal.SIGRTMIN
    old = signal.pthread_sigmask(signal.SIG_BLOCK, {sig})
    queued = 0
    try:
        while queued < limit:
            try:
                signal.pthread_kill(threading.get_ident(), sig)  # tgkill: queued, not merged, while blocked
            except OSError:
                break
            queued += 1
    finally:
        prev = signal.signal(sig, signal.SIG_IGN)  # discards what is pending
        signal.pthread_sigmask(signal.SIG_SETMASK, old)
        signal.signal(sig, prev)
    return queued


def _mq_refused() -> tuple[bool, str]:
    """mq_open(O_CREAT) must fail: RLIMIT_MSGQUEUE 0 leaves no bytes for a queue."""
    libc = _libc()
    if not hasattr(libc, "mq_open"):
        return False, "libc has no mq_open"
    name = b"/apifuzz-probe-mq"
    ctypes.set_errno(0)
    mqd = libc.mq_open(name, os.O_RDWR | os.O_CREAT | os.O_EXCL, 0o600, None)
    if mqd >= 0:
        libc.mq_close(mqd)
        libc.mq_unlink(name)
        return False, "a queue was made"
    return True, errno.errorcode.get(ctypes.get_errno(), "?")


def _lease_refused(work: str) -> tuple[bool, str]:
    """fcntl(F_SETLEASE, F_RDLCK) must fail with EPERM. A read lease needs only a read-only descriptor and owning
    the file, so without the refusal the sandbox could make host writers of any file it sees (git appending to a
    reflog in the bound .git) wait out fs.lease-break-time. Tried on a file of the probe's own."""
    path = os.path.join(work, "apifuzz-probe-lease")
    with open(path, "w", encoding="utf-8") as fh:
        fh.write("x")
    fd = os.open(path, os.O_RDONLY)
    try:
        fcntl.fcntl(fd, _F_SETLEASE, 0)  # F_RDLCK
    except OSError as exc:
        return exc.errno == errno.EPERM, errno.errorcode.get(exc.errno or 0, str(exc))
    else:
        fcntl.fcntl(fd, _F_SETLEASE, 2)  # F_UNLCK
        return False, "a read lease was taken"
    finally:
        os.close(fd)
        os.remove(path)


def _quota_checks() -> dict:
    """The per-user quotas the sandbox shares with the user's other programs: refused calls and capped limits."""
    r: dict[str, tuple[bool, str]] = {}
    nr = _SECCOMP_ARCH.get(os.uname().machine, (0, {}))[1]
    for name in _QUOTA_CALLS:
        if name in nr:
            r[f"seccomp: no {name} (shared quota)"] = _syscall_fails(nr[name], *_QUOTA_PROBE_ARGS[name])
    got = {n: resource.getrlimit(getattr(resource, n)) for n in QUOTA_RLIMITS}
    r["limits: per-user quotas capped (QUOTA_RLIMITS)"] = (
        all(got[n] == (c, c) for n, c in QUOTA_RLIMITS.items()), ", ".join(f"{n} {v}" for n, v in got.items()))
    cap = QUOTA_RLIMITS["RLIMIT_SIGPENDING"]
    queued = _rt_signals_queued(cap + 64)
    r["limits: queued signals stop at RLIMIT_SIGPENDING"] = (queued <= cap, f"{queued} queued")
    r["limits: no POSIX message queue (RLIMIT_MSGQUEUE 0)"] = _mq_refused()
    return r


def _bounded_tmpfs(path: str, mountinfo: str | None = None) -> tuple[bool, str]:
    """PATH is a tmpfs mount of at most SRV_MAX bytes."""
    if mountinfo is None:
        with open("/proc/self/mountinfo", encoding="utf-8") as fh:
            mountinfo = fh.read()
    fstype = ""
    for line in mountinfo.splitlines():
        parts = line.split()
        if parts[4].encode().decode("unicode_escape") == path:
            fstype = parts[parts.index("-") + 1]  # the last mount at PATH is the one in effect
    st = os.statvfs(path)
    size = st.f_blocks * st.f_frsize
    return fstype == "tmpfs" and 0 < size <= SRV_MAX, f"{fstype or 'no mount'}, {size} bytes"


def _writable_special(p: str) -> bool:
    """Can a FIFO or device node be opened for writing? ENXIO (a FIFO with no reader yet) counts as yes."""
    try:
        os.close(os.open(p, os.O_WRONLY | os.O_NONBLOCK | os.O_NOCTTY | os.O_CLOEXEC))
    except OSError as exc:
        return exc.errno == errno.ENXIO
    return True


def _mount_problems(work: str, mountinfo: str | None = None) -> list[str]:
    if mountinfo is None:
        with open("/proc/self/mountinfo", encoding="utf-8") as fh:
            mountinfo = fh.read()
    bad = []
    for line in mountinfo.splitlines():
        parts = line.split()
        point = parts[4].encode().decode("unicode_escape")
        opts = parts[5].split(",")
        fstype = parts[parts.index("-") + 1]
        if _is_under(point, work) or _is_under(point, "/dev") or _is_under(point, "/proc"):
            continue
        if point in MASKED and fstype == "tmpfs":
            continue
        if "ro" not in opts:
            bad.append(f"{point} ({fstype}) is writable")
    return bad


def _inherited_fds() -> list[int]:
    """The open descriptors without the close-on-exec flag. exec closes the others, so nothing inherited has it.
    Python 3.14 has one of its own with the flag: ctypes opens the program file."""
    listed = [int(x) for x in os.listdir("/proc/self/fd")]
    left = []
    for fd in listed:
        try:
            inherited = os.get_inheritable(fd)
        except OSError:  # the descriptor listdir used is closed again by now
            continue
        if inherited:
            left.append(fd)
    return sorted(left)


def _routes_out() -> list[str]:
    with open("/proc/net/route", encoding="utf-8") as fh:
        return [ln.split()[0] for ln in fh.read().splitlines()[1:] if ln.strip()]


def probe(scratch: str, outside: dict, targets, sockets=(), abstract=(), scan: bool = True, bounded=()) -> dict:
    """Checks run inside the sandbox. SCRATCH here is the writable work folder; BOUNDED, the folders that must
    be size-limited tmpfs mounts. Every value is (holds, detail)."""
    work = _real(scratch)
    r: dict[str, tuple[bool, str]] = {}
    fds = _inherited_fds()
    r["descriptors: only 0, 1 and 2 inherited"] = (fds == [0, 1, 2], ",".join(map(str, fds)))
    for n in NS_NAMES:
        inner = os.readlink(f"/proc/self/ns/{n}")
        r[f"namespace {n} is new"] = (inner != outside["ns"][n], inner)
    # Without --new-session the session leader sits outside the PID namespace and
    # getsid() reads 0; with it, the leader is inside (bwrap setsid()s its child).
    sid = os.getsid(0)
    r["new session"] = (sid not in (0, outside["sid"]), str(sid))
    names = sorted(n for _i, n in socket.if_nameindex())
    r["network: only loopback"] = (names == ["lo"], ",".join(names))
    routes = _routes_out()
    try:
        socket.create_connection(("192.0.2.1", 9), timeout=0.5).close()
        unreach = (False, "SUCCEEDED")
    except OSError as exc:
        # Only "network unreachable" proves there is no route; a timeout means a route exists.
        unreach = (exc.errno == errno.ENETUNREACH and not routes,
                   f"{errno.errorcode.get(exc.errno or 0, exc)}; routes: {','.join(routes) or 'none'}")
    r["network: no route out"] = unreach
    pids = [d for d in os.listdir("/proc") if d.isdigit()]
    r["pid: only the sandbox's processes"] = (len(pids) < 10, f"{len(pids)} processes visible")
    dev = set(os.listdir("/dev"))
    r["dev: minimal, no GPU or disk"] = (dev <= DEV_ALLOWED, ",".join(sorted(dev - DEV_ALLOWED)) or "minimal")
    try:
        libc = ctypes.CDLL(None, use_errno=True)
        pid = os.fork()
        if pid == 0:  # test in a child, so the probe itself stays in its namespace
            os._exit(0 if libc.unshare(0x10000000) != 0 else 1)
        _p, status = os.waitpid(pid, 0)
        r["no nested user namespace"] = (os.waitstatus_to_exitcode(status) == 0, "unshare(CLONE_NEWUSER)")
    except OSError as exc:
        r["no nested user namespace"] = (False, f"could not test: {exc}")
    bad = _mount_problems(work)
    r["mounts: read-only outside the work folder"] = (not bad, "; ".join(bad[:5]) or "ok")
    # Landlock: /tmp is a private tmpfs the mount allows writing to; Landlock must refuse it.
    # Only the errno Landlock and seccomp give counts (EROFS would prove nothing about Landlock).
    landlock_target = "/tmp/apifuzz-probe-landlock"
    r["landlock: no file made outside the work folder"] = _fails_with(
        "EACCES", lambda: os.close(os.open(landlock_target, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)))
    r["landlock: no FIFO made outside the work folder"] = _fails_with(
        "EACCES", lambda: os.mkfifo(landlock_target + ".fifo"))
    # The parent is bwrap's init, in the same user namespace: only Landlock's signal scope refuses this.
    r["landlock: no signal to a process outside the domain"] = _fails_with("EPERM", lambda: os.kill(os.getppid(), 0))
    r["seccomp: no Unix socket can be made"] = _fails_with("EACCES", lambda: socket.socket(socket.AF_UNIX).close())
    for name in ("dgram", "seqpacket"):
        r[f"seccomp: no {name} socketpair"] = _fails_with(
            "EACCES", lambda k=_SOCK_TYPES[name]: [s.close() for s in socket.socketpair(socket.AF_UNIX, k)])
    r["seccomp: a stream socketpair still works (asyncio)"] = (
        not _fails(lambda: [s.close() for s in socket.socketpair()])[0], "")
    nr = _SECCOMP_ARCH.get(os.uname().machine, (0, {"socket": -1}))[1]
    r["seccomp: no x32 syscall"] = _syscall_fails(_X32_BIT | nr["socket"], socket.AF_UNIX, socket.SOCK_STREAM, 0)
    r["seccomp: no io_uring"] = _syscall_fails(_NR_IO_URING_SETUP, 1, ctypes.create_string_buffer(120))
    r["seccomp: a foreign architecture (i386) is killed"] = _foreign_arch_killed()
    r.update(_other_process_checks(os.getppid()))
    r["seccomp: own limits can still be set"] = (not _fails(lambda: resource.setrlimit(
        resource.RLIMIT_NOFILE, resource.getrlimit(resource.RLIMIT_NOFILE)))[0], "")
    r["limits: no file grows past FILE_MAX"] = _file_size_capped(work)
    r.update(_quota_checks())
    r["seccomp: no file lease (F_SETLEASE)"] = _lease_refused(work)
    for b in bounded:
        r[f"disk: {_real(b)} is a tmpfs of at most SRV_MAX bytes"] = _bounded_tmpfs(_real(b))
    for t in targets:
        r.update(_write_attacks(_real(t), work))
    open_specials = []
    specials = _special_files(work) if scan else []
    for kind, p in specials:
        how = _unix_reachable(p) if kind == "socket" else ""
        if how:
            open_specials.append(f"socket {p} is reachable ({how})")
        elif kind != "socket" and _writable_special(p):
            open_specials.append(f"{kind} {p} is writable")
    if scan:
        r["special files: no reachable socket, FIFO or device outside the work folder"] = (
            not open_specials, "; ".join(open_specials[:5]) or f"{len(specials)} special files, none reachable")
    for p in sockets:
        how = _unix_reachable(p)
        r[f"socket {p} unreachable"] = (not how, how)
    for name in abstract:
        how = _unix_reachable("\0" + name)
        r[f"abstract socket @{name} unreachable"] = (not how, how)
    return {k: list(v) for k, v in r.items()}


def failed_checks(result: dict) -> list[str]:
    return [f"{k}: {v[1]}" for k, v in result.items() if not v[0]]


def scan_summary(result: dict) -> str:
    """The special-file scan's line for the console, or that it did not run."""
    hit = next((v for k, v in result.items() if k.startswith("special files:")), None)
    return f"special-file scan: {hit[1]}" if hit else "special-file scan: not run"


def run_probe(argv: list[str], python: str, scratch: str, targets, sockets=(), abstract=(),
              scan: bool = True, confined: bool = True, pass_fds=(), bounded=()) -> dict:
    """Run probe() inside the sandbox argv describes, through `confine` unless confined=False (a self-test's
    deliberately weak sandbox). SCRATCH is the writable work folder. Returns the result (empty if it did not run)."""
    args = {"scratch": scratch, "outside": outside_facts(), "targets": list(targets), "sockets": list(sockets),
            "abstract": list(abstract), "scan": scan, "bounded": list(bounded)}
    me = os.path.abspath(__file__)
    inner = [python, "-I", "-B", me, "probe", json.dumps(args)]
    if confined:
        inner = [python, "-I", "-B", me, "confine", _real(scratch), "--", *inner]
    try:
        proc = subprocess.run(  # nosec B603 - bwrap with our own argv and this file
            [*argv, *inner], capture_output=True, text=True, timeout=PROBE_TIMEOUT, check=False,
            env={"PATH": "/usr/bin:/bin"}, pass_fds=tuple(pass_fds),
        )
    except subprocess.TimeoutExpired:
        sys.stderr.write(f"api_fuzz: sandbox probe did not finish in {PROBE_TIMEOUT} s\n")
        return {}
    try:
        return json.loads(proc.stdout.strip().splitlines()[-1])
    except (ValueError, IndexError):
        sys.stderr.write(f"api_fuzz: sandbox probe did not run (rc {proc.returncode}): {proc.stderr[-1500:]}\n")
        return {}


# ---------------------------------------------------------------- outside, before and after the sandbox

def _ident(path: str) -> str:
    st = os.lstat(path)
    return f"{st.st_dev}:{st.st_ino}"


def record(scratch: str) -> dict:
    """Write SCRATCH/record.json before the sandbox starts: the device and inode of the scratch folder and of
    every folder in it, and the worktree's .git file. cleanup() trusts nothing else."""
    scratch = _real(scratch)
    ids = {scratch: _ident(scratch)}
    for name in sorted(os.listdir(scratch)):
        p = os.path.join(scratch, name)
        if stat.S_ISDIR(os.lstat(p).st_mode):
            ids[p] = _ident(p)
    tree = os.path.join(scratch, "tree")
    gitfile = None
    if os.path.lexists(os.path.join(tree, ".git")):
        with open(os.path.join(tree, ".git"), encoding="utf-8") as fh:
            gitfile = fh.read()
    rec = {"scratch": scratch, "ids": ids, "gitfile": gitfile}
    tmp = os.path.join(scratch, RECORD + ".tmp")
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(rec, fh)
    os.replace(tmp, os.path.join(scratch, RECORD))
    return rec


def _open_beneath(root_fd: int, rel: str) -> int:
    """Open REL under ROOT_FD one component at a time, never following a symlink. Returns a descriptor."""
    parts = [p for p in rel.split("/") if p]
    if not parts or any(p in (".", "..") for p in parts):
        raise ValueError(f"bad relative path {rel!r}")
    fd = os.dup(root_fd)
    try:
        for part in parts[:-1]:
            nxt = os.open(part, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW | os.O_CLOEXEC, dir_fd=fd)
            os.close(fd)
            fd = nxt
        return os.open(parts[-1], os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK | os.O_CLOEXEC, dir_fd=fd)
    finally:
        os.close(fd)


def collect(scratch: str, dest: str, rels) -> tuple[list[str], list[str]]:
    """Copy each regular file SCRATCH/REL of at most FILE_MAX bytes to DEST/basename(REL).

    Returns (copied, refused): a missing REL is neither; one that exists but is not a regular file, cannot be
    read, or is too large is refused and not copied."""
    copied, refused = [], []
    root = os.open(scratch, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW | os.O_CLOEXEC)
    try:
        for rel in rels:
            try:
                fd = _open_beneath(root, rel)
            except FileNotFoundError:
                continue
            except OSError as exc:
                refused.append(f"{rel}: cannot be opened safely ({errno.errorcode.get(exc.errno or 0, exc)})")
                continue
            try:
                st = os.fstat(fd)
                if not stat.S_ISREG(st.st_mode):
                    refused.append(f"{rel}: not a regular file")
                    continue
                if st.st_size > FILE_MAX:
                    refused.append(f"{rel}: {st.st_size} bytes, more than {FILE_MAX}")
                    continue
                target = os.path.join(dest, os.path.basename(rel))
                tmp = target + ".apifuzz-tmp"
                left = FILE_MAX
                with open(tmp, "wb") as out_fh:
                    while left > 0:
                        chunk = os.read(fd, min(1 << 20, left))
                        if not chunk:
                            break
                        out_fh.write(chunk)
                        left -= len(chunk)
                os.replace(tmp, target)
                copied.append(rel)
            finally:
                os.close(fd)
    finally:
        os.close(root)
    return copied, refused


def _make_removable(d: str) -> None:
    """u+rwx on D and every real folder under it (never through a symlink), so rmtree can empty them."""
    st = os.lstat(d)
    if not stat.S_ISDIR(st.st_mode):
        return
    os.chmod(d, stat.S_IMODE(st.st_mode) | stat.S_IRWXU)
    with os.scandir(d) as it:
        subdirs = [e.path for e in it if e.is_dir(follow_symlinks=False)]
    for sub in subdirs:
        _make_removable(sub)


def _git(repo: str, *args: str) -> int:
    env = {k: v for k, v in os.environ.items() if k not in ("GIT_DIR", "GIT_WORK_TREE", "GIT_EDITOR")}
    return subprocess.run(["git", "-C", repo, *args], capture_output=True, check=False,  # nosec B603 B607
                          env=env, timeout=120).returncode


def cleanup_problems(scratch: str) -> list[str]:
    """Why cleanup must not touch SCRATCH: a recorded path that is missing, a symlink, or another inode, or a
    worktree .git file that changed. Empty when everything matches the record (or nothing was recorded yet,
    which means the sandbox never started)."""
    bad = []
    try:
        st = os.lstat(scratch)
    except FileNotFoundError:
        return []
    if not stat.S_ISDIR(st.st_mode):
        return [f"{scratch} is not a folder"]
    root = os.open(scratch, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW | os.O_CLOEXEC)
    try:
        fd = _open_beneath(root, RECORD)
    except FileNotFoundError:
        return []
    except OSError as exc:
        return [f"{scratch}/{RECORD} cannot be read safely ({exc})"]
    finally:
        os.close(root)
    with os.fdopen(fd, encoding="utf-8") as fh:
        rec = json.load(fh)
    for path, ident in rec["ids"].items():
        try:
            st = os.lstat(path)
        except OSError:
            bad.append(f"{path} is missing")
            continue
        if stat.S_ISLNK(st.st_mode):
            bad.append(f"{path} is now a symlink")
        elif f"{st.st_dev}:{st.st_ino}" != ident:
            bad.append(f"{path} is another file now ({st.st_dev}:{st.st_ino}, recorded {ident})")
    if rec.get("gitfile") is not None and not bad:
        g = os.path.join(scratch, "tree", ".git")
        try:
            gst = os.lstat(g)
            with open(g, encoding="utf-8") as fh:
                same = stat.S_ISREG(gst.st_mode) and fh.read() == rec["gitfile"]
        except OSError:
            same = False
        if not same:
            bad.append(f"{g} changed")
    return bad


def cleanup(scratch: str, repo: str) -> int:
    """Remove this run's worktree and scratch folder, or refuse loudly (exit 3) and remove nothing."""
    scratch = os.path.abspath(scratch)
    bad = cleanup_problems(scratch)
    if bad:
        sys.stderr.write("api_fuzz: refusing to clean up, because the scratch folder no longer matches what was "
                         "recorded before the sandbox started:\n  " + "\n  ".join(bad)
                         + f"\napi_fuzz: nothing was removed. Inspect {scratch}, then remove it and its worktree "
                         f"record (git -C {repo} worktree list) by hand.\n")
        return 3
    if not os.path.lexists(scratch):
        return 0
    _make_removable(scratch)
    tree = os.path.join(scratch, "tree")
    rc = 0
    if os.path.isdir(tree) and not os.path.islink(tree):
        if _git(repo, "coworktree", "remove", "--force", tree) != 0 and _git(repo, "worktree", "remove", "--force",
                                                                                  tree) != 0:
            sys.stderr.write(f"api_fuzz: git could not remove the worktree {tree}\n")
            rc = 4
    shutil.rmtree(scratch, ignore_errors=True)
    if os.path.lexists(scratch):
        sys.stderr.write(f"api_fuzz: could not remove {scratch}\n")
        rc = 4
    return rc


def main(argv: list[str]) -> int:
    cmd0 = argv[:1]
    if cmd0 == ["probe"]:
        a = json.loads(argv[1])
        print(json.dumps(probe(a["scratch"], a["outside"], a["targets"], a["sockets"], a["abstract"], a["scan"],
                               a["bounded"])))
        return 0
    if cmd0 == ["confine"] and len(argv) > 3 and argv[2] == "--":
        close_inherited_fds()
        try:
            confine(argv[1])
        except (SandboxUnavailable, OSError) as exc:
            print(f"api_fuzz: refusing to run without a working sandbox: {exc}", file=sys.stderr)
            return 2
        os.execvp(argv[3], argv[3:])  # nosec B606 - the command run.sh or serve.sh gave, now confined
    if cmd0 == ["record"] and len(argv) == 2:
        record(argv[1])
        return 0
    if cmd0 == ["collect"] and len(argv) >= 3:
        _copied, refused = collect(argv[1], argv[2], argv[3:])
        for line in refused:
            print(f"api_fuzz: collect refused {line}", file=sys.stderr)
        return 1 if refused else 0
    if cmd0 == ["cleanup"] and len(argv) == 3:
        return cleanup(argv[1], argv[2])
    if cmd0 == ["limit"] and len(argv) > 3 and argv[1] in SCOPES and argv[2] == "--":
        try:
            ensure_bounded(argv, argv[1])
        except SandboxUnavailable as exc:
            print(f"api_fuzz: refusing to read the sandbox's output without a ceiling: {exc}", file=sys.stderr)
            return 2
        os.execvp(argv[3], argv[3:])  # nosec B606 - the reader run.sh gave, now in its scope
    if cmd0 != ["run"] or "--" not in argv:
        print(__doc__, file=sys.stderr)
        return 64
    close_inherited_fds()
    full = list(argv)
    i = argv.index("--")
    opts, cmd = argv[1:i], argv[i + 1:]
    scratch, ro, pythons, work, report, bounded = opts[0], [], [], opts[0], "", []
    rest = opts[1:]
    while rest:
        flag, value = rest.pop(0), rest.pop(0)
        if flag == "--ro":
            ro.append(value)
        elif flag == "--python":
            pythons.append(value)
        elif flag == "--work":
            work = value
        elif flag == "--report":
            report = value
        elif flag == "--bounded":
            bounded.append(value)
        else:
            print(f"api_fuzz: sandbox.py run: unknown option {flag}", file=sys.stderr)
            return 64
    try:
        bwrap = find_bwrap()
        require_landlock()
        limits = ensure_bounded(full, "sandbox")
        # This file's folder too: the probe and confine run this file inside the sandbox.
        here = os.path.dirname(os.path.abspath(__file__))
        sb = build_argv(bwrap, scratch, [*ro, here, *interpreter_roots(pythons)], work, bounded)
        # Every read-only input is attacked: the --ro folders, the scratch folder and the folders in it.
        rs, rw = _real(scratch), _real(work)
        targets = [p for p in ro if os.path.isdir(p)]
        if rw != rs:
            targets += [rs] + [os.path.join(rs, n) for n in sorted(os.listdir(rs))
                               if os.path.isdir(os.path.join(rs, n)) and not os.path.islink(os.path.join(rs, n))
                               and os.path.join(rs, n) != rw]
        result = run_probe(sb, pythons[0], work, targets, bounded=bounded)
        if result:
            result[LIMITS_KEY] = [limits_ok(cgroup_limits(), "sandbox"), limits]
        if report:
            with open(report, "w", encoding="utf-8") as fh:
                json.dump(result, fh, indent=1)
        failed = failed_checks(result) if result else ["the probe did not run"]
        if failed:
            raise SandboxUnavailable("the sandbox failed its checks:\n  " + "\n  ".join(failed))
    except (SandboxUnavailable, OSError, subprocess.SubprocessError) as exc:
        print(f"api_fuzz: refusing to run without a working sandbox: {exc}", file=sys.stderr)
        return 2
    print(f"api_fuzz: sandbox checks passed ({len(result)} checks; {scan_summary(result)}); "
          f"starting {os.path.basename(cmd[0])} in bwrap", flush=True)
    os.execv(sb[0], [*sb, pythons[0], "-I", "-B", os.path.abspath(__file__), "confine", rw, "--", *cmd])  # nosec B606
    return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
