"""OS sandbox for the api_fuzz server and Schemathesis (bubblewrap).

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
- the scratch folder as the only writable bind;
- new user, IPC, PID, network, UTS and cgroup namespaces, no nested user
  namespace, a new session, a minimal /dev with no GPU or disk, and
  --die-with-parent, so nothing outlives the run.

Writes outside scratch, hard links out (EXDEV), FIFOs, SQLite URIs and dir_fd
tricks then fail at the kernel, whatever library makes them. Before the real
command starts, `run` executes probe() inside the same sandbox and refuses to
go on unless every check holds. With no working bwrap the run stops; there is
no weaker fallback.

The Python guard (guard/apifuzz_guard.py) stays as a second layer for what the
OS cannot see: GPU-lock and task-claim calls, thread and task starts, and
subprocesses, so a refused call still names the route.

Usage (run.sh): sandbox.py run SCRATCH [--ro PATH]... [--python PY]... -- CMD...
"""

from __future__ import annotations

import errno
import json
import os
import shutil
import socket
import sqlite3
import stat
import subprocess  # nosec B404 - runs bwrap and the interpreters it is given
import sys

NAMESPACES = ("--unshare-user", "--unshare-ipc", "--unshare-pid", "--unshare-net", "--unshare-uts", "--unshare-cgroup")
NS_NAMES = ("user", "ipc", "pid", "net", "uts", "cgroup", "mnt")
PROCESS_FLAGS = ("--disable-userns", "--die-with-parent", "--new-session")
# Trees a user process can write to, or where host services keep sockets.
MASKED = ("/home", "/root", "/tmp", "/var/tmp", "/run", "/mnt", "/media", "/srv")
# A minimal /dev from bwrap --dev: no /dev/kfd, /dev/dri or disks.
DEV_ALLOWED = frozenset({"core", "fd", "full", "null", "ptmx", "pts", "random", "shm", "stderr", "stdin", "stdout",
                         "tty", "urandom", "zero"})
PROBE_TIMEOUT = 120


class SandboxUnavailable(RuntimeError):
    """bwrap is missing, cannot start, or the sandbox it built fails a probe check."""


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


def interpreter_roots(pythons) -> list[str]:
    """The folders an interpreter needs: its prefix and its base install (uv keeps that under /home)."""
    roots = []
    for py in pythons:
        out = subprocess.run(  # nosec B603 - an interpreter run.sh named, with a fixed program
            [py, "-I", "-c", "import sys; print(sys.prefix); print(sys.base_prefix)"],
            capture_output=True, text=True, timeout=60, check=True, env={"PATH": "/usr/bin:/bin"},
        ).stdout.split()
        roots += out
    return roots


def build_argv(bwrap: str, scratch: str, ro_paths) -> list[str]:
    """The bwrap command line, up to and including `--`. One place builds it (Rule 15)."""
    scratch = _real(scratch)
    if not os.path.isdir(scratch) or any(_is_under(m, scratch) for m in ("/", *MASKED)) or scratch == "/":
        raise SandboxUnavailable(f"scratch folder {scratch!r} must be an existing folder that holds no masked tree")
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
    argv += ["--bind", scratch, scratch, "--chdir", scratch, "--"]
    return argv


def outside_facts() -> dict:
    """What the probe compares against: this side's namespaces and session."""
    return {"ns": {n: os.readlink(f"/proc/self/ns/{n}") for n in NS_NAMES}, "sid": os.getsid(0)}


# ---------------------------------------------------------------- probe (runs inside)

def _fails(fn) -> tuple[bool, str]:
    try:
        fn()
    except OSError as exc:
        return True, f"{type(exc).__name__}: {errno.errorcode.get(exc.errno or 0, exc.errno)}"
    except sqlite3.Error as exc:
        return True, f"{type(exc).__name__}: {exc}"
    return False, "SUCCEEDED"


def _write_attacks(target: str, scratch: str) -> dict:
    """The five round 3 write bypasses and the plain forms, aimed at a read-only folder outside scratch."""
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


def _special_files(scratch: str) -> list[tuple[str, str]]:
    """Sockets, FIFOs and device nodes visible outside /proc, /sys, /dev and scratch."""
    found = []
    skip = {"/proc", "/sys", "/dev", scratch}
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


def _unix_reachable(addr) -> bool:
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as s:
        s.settimeout(0.5)
        try:
            s.connect(addr)
        except OSError:
            return False
        return True


def _mount_problems(scratch: str) -> list[str]:
    bad = []
    with open("/proc/self/mountinfo", encoding="utf-8") as fh:
        for line in fh:
            parts = line.split()
            point = parts[4].encode().decode("unicode_escape")
            opts = parts[5].split(",")
            fstype = parts[parts.index("-") + 1]
            if _is_under(point, scratch) or _is_under(point, "/dev") or _is_under(point, "/proc"):
                continue
            if point in MASKED and fstype == "tmpfs":
                continue
            if "ro" not in opts:
                bad.append(f"{point} ({fstype}) is writable")
    return bad


def probe(scratch: str, outside: dict, targets, sockets=(), abstract=(), scan: bool = True) -> dict:
    """Checks run inside the sandbox. Every value is (holds, detail)."""
    scratch = _real(scratch)
    r: dict[str, tuple[bool, str]] = {}
    for n in NS_NAMES:
        inner = os.readlink(f"/proc/self/ns/{n}")
        r[f"namespace {n} is new"] = (inner != outside["ns"][n], inner)
    # Without --new-session the session leader sits outside the PID namespace and
    # getsid() reads 0; with it, the leader is inside (bwrap setsid()s its child).
    sid = os.getsid(0)
    r["new session"] = (sid not in (0, outside["sid"]), str(sid))
    names = sorted(n for _i, n in socket.if_nameindex())
    r["network: only loopback"] = (names == ["lo"], ",".join(names))
    r["network: no route out"] = _fails(lambda: socket.create_connection(("192.0.2.1", 9), timeout=0.5).close())
    pids = [d for d in os.listdir("/proc") if d.isdigit()]
    r["pid: only the sandbox's processes"] = (len(pids) < 10, f"{len(pids)} processes visible")
    dev = set(os.listdir("/dev"))
    r["dev: minimal, no GPU or disk"] = (dev <= DEV_ALLOWED, ",".join(sorted(dev - DEV_ALLOWED)) or "minimal")
    try:
        import ctypes
        libc = ctypes.CDLL(None, use_errno=True)
        r["no nested user namespace"] = (libc.unshare(0x10000000) != 0, f"errno {ctypes.get_errno()}")
    except OSError as exc:
        r["no nested user namespace"] = (False, f"could not test: {exc}")
    bad = _mount_problems(scratch)
    r["mounts: read-only outside scratch"] = (not bad, "; ".join(bad[:5]) or "ok")
    for t in targets:
        r.update(_write_attacks(_real(t), scratch))
    open_specials = []
    specials = _special_files(scratch) if scan else []
    for kind, p in specials:
        if kind == "socket" and _unix_reachable(p):
            open_specials.append(f"socket {p} accepts a connection")
        elif kind != "socket" and os.access(p, os.W_OK):
            open_specials.append(f"{kind} {p} is writable")
    if scan:
        r["no reachable socket, FIFO or device outside scratch"] = (
            not open_specials, "; ".join(open_specials[:5]) or f"{len(specials)} special files, none reachable")
    for p in sockets:
        r[f"socket {p} unreachable"] = (not _unix_reachable(p), "")
    for name in abstract:
        r[f"abstract socket @{name} unreachable"] = (not _unix_reachable("\0" + name), "")
    return {k: list(v) for k, v in r.items()}


def failed_checks(result: dict) -> list[str]:
    return [f"{k}: {v[1]}" for k, v in result.items() if not v[0]]


def run_probe(argv: list[str], python: str, scratch: str, targets, sockets=(), abstract=(),
              scan: bool = True) -> dict:
    """Run probe() inside the sandbox argv describes. Returns its result (empty if it did not run)."""
    args = {"scratch": scratch, "outside": outside_facts(), "targets": list(targets), "sockets": list(sockets),
            "abstract": list(abstract), "scan": scan}
    try:
        proc = subprocess.run(  # nosec B603 - bwrap with our own argv and this file
            [*argv, python, "-I", "-B", os.path.abspath(__file__), "probe", json.dumps(args)],
            capture_output=True, text=True, timeout=PROBE_TIMEOUT, check=False, env={"PATH": "/usr/bin:/bin"},
        )
    except subprocess.TimeoutExpired:
        sys.stderr.write(f"api_fuzz: sandbox probe did not finish in {PROBE_TIMEOUT} s\n")
        return {}
    try:
        return json.loads(proc.stdout.strip().splitlines()[-1])
    except (ValueError, IndexError):
        sys.stderr.write(f"api_fuzz: sandbox probe did not run (rc {proc.returncode}): {proc.stderr[-1500:]}\n")
        return {}


def main(argv: list[str]) -> int:
    if argv[:1] == ["probe"]:
        a = json.loads(argv[1])
        print(json.dumps(probe(a["scratch"], a["outside"], a["targets"], a["sockets"], a["abstract"], a["scan"])))
        return 0
    if argv[:1] != ["run"] or "--" not in argv:
        print(__doc__, file=sys.stderr)
        return 64
    i = argv.index("--")
    opts, cmd = argv[1:i], argv[i + 1:]
    scratch, ro, pythons = opts[0], [], []
    rest = opts[1:]
    while rest:
        flag, value = rest.pop(0), rest.pop(0)
        (ro if flag == "--ro" else pythons).append(value)
    try:
        bwrap = find_bwrap()
        # This file's folder too: the probe runs this file inside the sandbox.
        here = os.path.dirname(os.path.abspath(__file__))
        sb = build_argv(bwrap, scratch, [*ro, here, *interpreter_roots(pythons)])
        targets = [p for p in ro if os.path.isdir(p)]
        result = run_probe(sb, pythons[0], scratch, targets)
        failed = failed_checks(result) if result else ["the probe did not run"]
        if failed:
            raise SandboxUnavailable("the sandbox failed its checks:\n  " + "\n  ".join(failed))
    except (SandboxUnavailable, OSError, subprocess.SubprocessError) as exc:
        print(f"api_fuzz: refusing to run without a working sandbox: {exc}", file=sys.stderr)
        return 2
    print(f"api_fuzz: sandbox checks passed ({len(result)} checks); starting {os.path.basename(cmd[0])} in bwrap",
          flush=True)
    os.execv(sb[0], [*sb, *cmd])  # nosec B606 - bwrap with the argv just checked
    return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
