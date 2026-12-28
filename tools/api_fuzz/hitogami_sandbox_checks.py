"""The self-test of sandbox.py, run.sh and serve.sh: build the real sandbox and attack it from inside."""

from __future__ import annotations

import errno
import fcntl
import json
import os
import pathlib
import re
import shlex
import socket
import stat
import subprocess  # nosec B404 - runs this tool's own scripts, and git with a fixed argument list
import sys
import tempfile
import time

from hitogami_routes import SANDBOX
from hitogami_triage import LINE_MAX, LogLines, guard_records, run_triage

def _listen_unix(path) -> socket.socket:
    s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    s.bind(path)
    s.listen(4)
    return s


def _token_pids(token: str, prefix: bytes = b"") -> list[int]:
    """PIDs whose command line holds token (our own sandboxed sleep), excluding this process."""
    pids = []
    for d in os.listdir("/proc"):
        if d.isdigit() and int(d) != os.getpid():
            try:
                cmd = pathlib.Path(f"/proc/{d}/cmdline").read_bytes()
                if token.encode() in cmd and cmd.startswith(prefix):
                    pids.append(int(d))
            except OSError:
                continue
    return pids


def _selftest_env() -> dict:
    """The environment the self-test gives sandbox.py: PATH only (ensure_bounded finds the user's systemd)."""
    return {"PATH": os.environ.get("PATH", "/usr/bin:/bin")}


def _io_uring_enabled() -> bool:
    try:
        return pathlib.Path("/proc/sys/kernel/io_uring_disabled").read_text().strip() == "0"
    except OSError:
        return True


def _quota_call_keys() -> list[str]:
    """The refused shared-quota calls, listed here rather than read from sandbox.py, so dropping one there fails."""
    names = ("inotify_init1", "fanotify_init", "add_key", "request_key", "keyctl", "io_setup")
    if os.uname().machine == "x86_64":
        names = ("inotify_init", *names)  # aarch64 has no inotify_init
    return [f"seccomp: no {n} (shared quota)" for n in names]


def _other_process_keys() -> list[str]:
    names = ("prlimit", "setpriority", "sched_setaffinity", "sched_setscheduler", "sched_setparam", "sched_setattr",
             "ioprio_set")
    return [f"seccomp: no {n} change to another process" for n in names] + [
        "seccomp: no setpriority on a whole process group", "seccomp: no ioprio_set on a whole process group"]


def _die_with_parent_selftest(argv: list[str]) -> tuple[bool, str]:
    """SIGKILL the process that started bwrap; the sandboxed command must die with it."""
    token = f"30.{os.getpid()}{int(time.time() * 1000) % 100000}"
    parent = subprocess.Popen(  # nosec B603 - our own interpreter and the argv under test
        [sys.executable, "-c", "import subprocess, sys, time; subprocess.Popen(sys.argv[1:]); time.sleep(60)",
         *argv, "sleep", token])
    try:
        deadline = time.monotonic() + 20
        # Wait for the command itself: killing the parent while bwrap is still
        # setting up races bwrap's own PR_SET_PDEATHSIG.
        while time.monotonic() < deadline and not _token_pids(token, b"sleep\0"):
            time.sleep(0.05)
        if not _token_pids(token, b"sleep\0"):
            return False, "the sandboxed sleep never started"
    finally:
        parent.kill()
        parent.wait(10)
    deadline = time.monotonic() + 10
    while time.monotonic() < deadline and [p for p in _token_pids(token) if p != parent.pid]:
        time.sleep(0.05)
    left = [p for p in _token_pids(token) if p != parent.pid]
    for pid in left:  # our own sandboxed sleep, found by its unique argument
        try:
            os.kill(pid, 9)
        except OSError:
            pass
    return not left, f"left alive: {left}"


def _run_sh_triage_rc_selftest(check, run_sh: str) -> None:
    """score7 L4 (N9): run.sh's own lines from the triage to its exit, run with a stand-in triage. A triage killed
    (as at the reader scope's ceiling, SIGKILL, or SIGTERM) must end the run with exit 2; a triage's 0, 1 or 2 is kept."""
    start = run_sh.find('set +e\n"${READER[@]}" "$PY" "$HELPER" triage ')
    tail = run_sh[start:] if start >= 0 else "exit 99\n"
    with tempfile.TemporaryDirectory(prefix="aa2-apifuzz-selftest-rc.") as d:
        got = {}
        for name, body in (("killed", "kill -KILL $$"), ("terminated", "kill -TERM $$"),
                           ("findings", "exit 1"), ("clean", "exit 0")):
            fake = pathlib.Path(d) / f"{name}.sh"
            fake.write_text(body + "\n", encoding="utf-8")
            prelude = (f"set -euo pipefail\nREADER=()\nPY=bash\nHELPER={shlex.quote(str(fake))}\n"
                       f"out={shlex.quote(d)}\nst_rc=0\nkept=1\nmeta=()\nt0=$SECONDS\n")
            proc = subprocess.run(["bash", "-c", prelude + tail], capture_output=True, text=True,  # nosec B603 B607
                                  timeout=30, check=False)
            got[name] = (proc.returncode, "tool error" in proc.stderr)
    check(start >= 0 and got == {"killed": (2, True), "terminated": (2, True), "findings": (1, False), "clean": (0, False)},
          f"triage: run.sh ends a killed or terminated triage with exit 2, and keeps a triage's own 0 or 1 (score7 N9; {got})")


def run_sandbox_selftest(check) -> None:
    """Build the real sandbox and attack it from inside; also prove the probe catches a weakened one."""
    sb = SANDBOX
    here = str(pathlib.Path(__file__).resolve().parent)
    try:
        sb.find_bwrap(path="/nonexistent")
        check(False, "sandbox: a missing bwrap is refused")
    except sb.SandboxUnavailable:
        check(True, "sandbox: a missing bwrap is refused")
    proc = subprocess.run(  # nosec B603 - this tool's own sandbox.py, with no bwrap on PATH
        [sys.executable, "-B", str(pathlib.Path(here) / "sandbox.py"), "run", here, "--", "true"],
        capture_output=True, text=True, timeout=60, env={"PATH": "/nonexistent"}, check=False)
    check(proc.returncode == 2 and "bubblewrap" in proc.stderr and "refusing" in proc.stderr,
          f"sandbox: run refuses, exit 2, without bwrap; no weaker mode (rc {proc.returncode})")
    # A read-only input that is in fact writable (here: one inside scratch) must stop the run.
    with tempfile.TemporaryDirectory(prefix="aa2-apifuzz-selftest-run.") as rs:
        (pathlib.Path(rs) / "in").mkdir()
        try:
            proc = subprocess.run(  # nosec B603 - this tool's own sandbox.py
                [sys.executable, "-B", str(pathlib.Path(here) / "sandbox.py"), "run", rs, "--ro", str(pathlib.Path(rs) / "in"),
                 "--python", sys.executable, "--", "true"],
                capture_output=True, text=True, timeout=sb.PROBE_TIMEOUT + 30,
                env={"PATH": os.environ.get("PATH", "/usr/bin:/bin")}, check=False)
            rc_, err_ = proc.returncode, proc.stderr
        except subprocess.TimeoutExpired:
            rc_, err_ = None, "timed out"
        check(rc_ == 2 and "failed its checks" in err_ and "dir_fd open" in err_,
              f"sandbox: run refuses, exit 2, when a probe check fails (rc {rc_})")
    run_sh = (pathlib.Path(here) / "run.sh").read_text(encoding="utf-8")
    serve_sh = (pathlib.Path(here) / "serve.sh").read_text(encoding="utf-8")
    check(re.search(r'SANDBOX=\("\$PY" -I -B "\$HERE/sandbox\.py"\)', run_sh) is not None
          and re.search(r'"\$\{SANDBOX\[@\]\}" run "\$scratch" --work "\$work".*\n.*-- bash "\$HERE/serve\.sh" </dev/null',
                        run_sh) is not None
          and "unshare" not in run_sh, "sandbox: run.sh starts serve.sh only through sandbox.py run, stdin closed")
    rec_at, run_at = run_sh.find('"${SANDBOX[@]}" record "$scratch"'), run_sh.find('"${SANDBOX[@]}" run "$scratch"')
    check(0 < rec_at < run_at, "sandbox: run.sh records the scratch folder before the sandbox starts")
    check('"${SANDBOX[@]}" cleanup "$scratch" "$REPO"' in run_sh and "rm -rf" not in run_sh
          and "worktree remove" not in run_sh and "cp --remove-destination" not in run_sh
          and run_sh.count('"${SANDBOX[@]}" collect "$scratch" "$out" "${OUTPUTS[@]}"') == 2,
          "sandbox: run.sh copies outputs and removes scratch only through sandbox.py collect and cleanup")
    check('READER=("${SANDBOX[@]}" limit reader --)' in run_sh
          and run_sh.count('"${READER[@]}" "${SANDBOX[@]}" collect "$scratch" "$out" "${OUTPUTS[@]}"') == 2
          and re.search(r'\n"\$\{READER\[@\]\}" "\$PY" "\$HELPER" triage ', run_sh) is not None
          and run_sh.count('"$HELPER" triage') == 1,
          "sandbox: run.sh runs collect and the triage only under sandbox.py's reader scope (score6 M1)")
    _run_sh_triage_rc_selftest(check, run_sh)
    server_cmd = re.search(
        r'confine "\$srv" --\s*\\\n(.*?app\.py)', serve_sh, re.S)
    check(server_cmd is not None
          and re.search(r'(?m)^[ \t]*(?:[^#\n]*[ \t])?OPENBLAS_NUM_THREADS=1(?:[ \t\\]|$)',
                        server_cmd.group(1)) is not None,
          "sandbox: serve.sh pins OPENBLAS_NUM_THREADS=1 in the server environment (#3432)")
    check(re.search(r'exec "\$APIFUZZ_PY" -I -B "\$APIFUZZ_SANDBOX" confine "\$srv" --', serve_sh) is not None
          and 'AA2_APIFUZZ_LOCAL_DIR="$srv"' in serve_sh and 'cd "$work/st"' in serve_sh,
          "sandbox: serve.sh starts the server confined to work/srv, and Schemathesis from work/st")
    check({"/home", "/tmp", "/var/tmp", "/run", "/root"} <= set(sb.MASKED),
          "sandbox: /home, /root, /tmp, /var/tmp and /run are masked")
    check('--bounded "$work/srv"' in run_sh
          and 'if [ -n "${srv:-}" ] && ! "$APIFUZZ_PY" -I -B "$APIFUZZ_SANDBOX" collect "$srv" "$out" guard/guard.jsonl; then'
          in serve_sh and serve_sh.find("guard/guard.jsonl; then") < serve_sh.find("trap stop EXIT")
          and "work/out/guard.jsonl" in run_sh and "work/srv/guard" not in run_sh,
          "sandbox: the server's folder is a bounded tmpfs, and serve.sh copies the guard log out of it")
    check(re.search(r'for f in "\$\{OUTPUTS\[@\]\}".*; do rm -f "\$out/\$\{f##\*/\}"; done', run_sh) is not None
          and run_sh.find('rm -f "$out/${f##*/}"') < run_sh.find('"${SANDBOX[@]}" run "$scratch"')
          and re.search(r'for f in server\.log filter\.log serve\.result schemathesis\.ndjson; do\n\s+\[ -f "\$out/\$f" \] \|\|',
                        run_sh) is not None and 'if [ "$collect_rc" != 0 ]; then' in run_sh,
          "sandbox: run.sh clears OUT's old outputs first, and exits 2 when collect refuses one or a read file is missing")
    check(not re.search(r'echo "api_fuzz:[^\n]*\$out/', serve_sh),
          "sandbox: serve.sh's errors do not point at scratch files that cleanup deletes (score5 N1)")
    with tempfile.TemporaryDirectory(prefix="aa2-apifuzz-selftest-cg.") as cg:
        cgp = pathlib.Path(cg)
        (cgp / "root" / "a" / "b").mkdir(parents=True)
        (cgp / "cgroup").write_text("0::/a/b\n", encoding="utf-8")
        for rel, mem, swap, pids, idle in (("a/b", "max", "max", "300", "0"), ("a", "1000", "0", "max", "1"),
                                           ("", "500", "max", "200", "0")):
            for name, value in (("memory.max", mem), ("memory.swap.max", swap), ("pids.max", pids), ("cpu.idle", idle)):
                (cgp / "root" / rel / name).write_text(value + "\n", encoding="utf-8")
        got_cg = sb.cgroup_limits(str(cgp / "cgroup"), str(cgp / "root"))
        for rel in ("", "a"):
            for name, value in (("memory.max", "max"), ("memory.swap.max", "max"), ("cpu.idle", "0")):
                (cgp / "root" / rel / name).write_text(value + "\n", encoding="utf-8")
        got_none = sb.cgroup_limits(str(cgp / "cgroup"), str(cgp / "root"))
    check(got_cg == {"memory.max": 500, "memory.swap.max": 0, "pids.max": 200, "cpu.idle": 1}
          and got_none == {"memory.max": None, "memory.swap.max": None, "pids.max": 200, "cpu.idle": 0},
          f"sandbox: cgroup_limits takes the tightest ceiling up the tree, None when there is none ({got_cg}, {got_none})")
    shm_info = "36 35 0:31 / /dev/shm rw,nosuid,nodev shared:3 - tmpfs tmpfs rw\n"
    shm_ok, shm_detail = sb._bounded_tmpfs("/dev/shm", shm_info)
    check(os.statvfs("/dev/shm").f_blocks * os.statvfs("/dev/shm").f_frsize > sb.SRV_MAX and not shm_ok,
          f"sandbox: a tmpfs larger than SRV_MAX fails the bounded-folder check (score6 L3; {shm_detail})")
    tight = {"memory.max": sb.MEMORY_MAX, "memory.swap.max": 0, "pids.max": sb.TASKS_MAX, "cpu.idle": 1}
    loose = {"memory": dict(tight, **{"memory.max": sb.MEMORY_MAX + 1}), "no memory": dict(tight, **{"memory.max": None}),
             "swap": dict(tight, **{"memory.swap.max": 1}), "no swap ceiling": dict(tight, **{"memory.swap.max": None}),
             "tasks": dict(tight, **{"pids.max": sb.TASKS_MAX + 1}), "no tasks": dict(tight, **{"pids.max": None}),
             "CPU weight": dict(tight, **{"cpu.idle": 0})}
    check(sb.limits_ok(tight, "sandbox") and not any(sb.limits_ok(v, "sandbox") for v in loose.values())
          and not sb.limits_ok(tight, "reader")
          and sb.limits_ok(dict(tight, **{"memory.max": sb.READER_MEMORY_MAX, "pids.max": sb.READER_TASKS_MAX}), "reader"),
          "sandbox: limits_ok needs memory, no swap, tasks and an idle CPU weight, each as tight as the scope's")
    # Both places that decide (ensure_bounded before the sandbox, and the probe report after it) go through it:
    # inside a scope that is too loose in any one way, `run` and `limit` refuse instead of going on (score6 L3, N1).
    scoped = ("import json, os, sys; sys.path.insert(0, sys.argv[1]); import sandbox; "
              "sandbox.cgroup_limits = lambda *a: json.loads(sys.argv[4]); os.environ[sys.argv[2]] = sys.argv[3]; "
              "sandbox.shutil.which = lambda n, path=None: '/usr/bin/bwrap' if n == 'bwrap' else None; "
              "sys.exit(sandbox.main(sys.argv[5:]))")
    cases = [("run", "1", name, v, "did not set the sandbox ceilings") for name, v in loose.items()]
    cases += [("limit", "1", "memory", dict(tight, **{"memory.max": sb.READER_MEMORY_MAX + 1}),
               "did not set the reader ceilings"),
              ("run", "0", "none", dict.fromkeys(tight), "systemd-run is not installed"),
              ("limit", "0", "none", dict.fromkeys(tight), "systemd-run is not installed")]
    for cmd, flag, name, found, want in cases:
        args = ["run", here, "--python", sys.executable, "--", "true"] if cmd == "run" else ["limit", "reader", "--", "true"]
        up = subprocess.run([sys.executable, "-I", "-B", "-c", scoped, here, sb._SCOPED_ENV, flag,  # nosec B603
                             json.dumps(found), *args], capture_output=True, text=True, timeout=60, check=False)
        check(up.returncode == 2 and want in up.stderr,
              f"sandbox {cmd}: a scope with a loose or missing ceiling ({name}) is refused, exit 2: {want} "
              f"(rc {up.returncode})")
    # The real reader scope: the command runs in a cgroup with the reader's ceilings, and allocating past
    # READER_MEMORY_MAX kills it (no swap to spill into).
    show = ("import json, sys; sys.path.insert(0, sys.argv[1]); import sandbox; "
            "print(json.dumps(sandbox.cgroup_limits()))")
    lim = subprocess.run([sys.executable, "-I", "-B", str(pathlib.Path(here) / "sandbox.py"), "limit", "reader", "--",  # nosec B603
                          sys.executable, "-I", "-B", "-c", show, here], capture_output=True, text=True, timeout=60,
                         env=_selftest_env(), check=False)
    try:
        got_lim = json.loads(lim.stdout.strip().splitlines()[-1])
    except (ValueError, IndexError):
        got_lim = {"rc": lim.returncode, "err": lim.stderr[-300:]}
    check(got_lim == {"memory.max": sb.READER_MEMORY_MAX, "memory.swap.max": 0, "pids.max": sb.READER_TASKS_MAX,
                      "cpu.idle": 1},
          f"sandbox limit reader: the reader runs with its memory, swap, task and CPU ceilings ({got_lim})")
    hog = subprocess.run([sys.executable, "-I", "-B", str(pathlib.Path(here) / "sandbox.py"), "limit", "reader", "--",  # nosec B603
                          sys.executable, "-I", "-B", "-c",
                          f"b = b'x' * ({sb.READER_MEMORY_MAX} + (256 << 20)); print('ALLOCATED', len(b))"],
                         capture_output=True, text=True, timeout=120, env=_selftest_env(), check=False)
    check(hog.returncode in (-9, 137) and "ALLOCATED" not in hog.stdout,
          f"sandbox limit reader: allocating past READER_MEMORY_MAX is killed, not swapped (rc {hog.returncode})")
    with tempfile.TemporaryDirectory(prefix="aa2-apifuzz-selftest-big.") as bg:
        bgp = pathlib.Path(bg)
        (bgp / "guard.jsonl").write_bytes(b"\0" * 4096 + b'{"rule": "write"}\n{"rule": "x"}\n')
        recs = list(guard_records(bgp / "guard.jsonl"))
        check(recs == [{"rule": "write"}, {"rule": "x"}],
              f"triage: NUL padding in the guard log does not swallow the record after it (score5 L3; {recs})")
        (bgp / "long.log").write_bytes(b"x" * (LINE_MAX + (3 << 20)) + b"\nkept\n" + b"\0" * (3 << 20) + b"also\n")
        long_lines = LogLines(bgp / "long.log")
        got_l = (list(long_lines), long_lines.skipped)
        check(got_l == (["kept", "also", ""], 1),
              f"triage: a line over LINE_MAX is skipped and counted, NULs are dropped, the rest is read ({got_l[1]})")
        (bgp / "r.ndjson").write_text("", encoding="utf-8")
        with open(bgp / "server.log", "wb") as fh:
            fh.truncate(sb.FILE_MAX + 1)
        trc = run_triage(bgp / "r.ndjson", bgp / "server.log", bgp / "o", {}, guard_log=bgp / "guard.jsonl")
        check(trc == 2 and not (bgp / "o").exists(),
              f"triage: an input over FILE_MAX is a tool error, and is not read (score5 L3; rc {trc})")
    try:
        bwrap = sb.find_bwrap()
    except sb.SandboxUnavailable as exc:
        check(False, f"sandbox: bwrap is needed for the live checks ({exc})")
        return
    base = pathlib.Path(tempfile.mkdtemp(prefix="aa2-apifuzz-selftest-sbx."))
    hidden_dirs = [pathlib.Path(tempfile.mkdtemp(prefix="aa2-apifuzz-selftest-hidden.", dir=d))
                   for d in ("/tmp", "/var/tmp", os.environ.get("XDG_RUNTIME_DIR") or "") if d and os.path.isdir(d)]
    abstract = f"aa2-apifuzz-selftest-{os.getpid()}"
    listeners = []
    try:
        scratch, outside = base / "scratch", base / "outside"
        scratch.mkdir()
        outside.mkdir()
        (outside / "victim.txt").write_text("orig", encoding="utf-8")
        socks = [str(d / "s.sock") for d in hidden_dirs]
        listeners = [_listen_unix(x) for x in socks]
        a = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        a.bind("\0" + abstract)
        a.listen(4)
        listeners.append(a)
        # A venv of uv, with a Python that names its real base folder (3.11 and later).
        real, alias, env = base / "python-1.2.3", base / "python-1.2", base / "env"
        for folder in (real, env):
            (folder / "bin").mkdir(parents=True)
        alias.symlink_to(real)
        (real / "bin/python").write_text(f"#!/bin/sh\nprintf '%s\\n' '{env}' '{real}'\n", encoding="utf-8")
        (real / "bin/python").chmod(0o755)
        (env / "bin/python").symlink_to(alias / "bin/python")
        roots = sb.interpreter_roots([str(env / "bin/python")])
        check(roots == [str(env), str(real), str(alias)],
              f"sandbox: the version symlink of a uv interpreter is one of its folders ({roots})")
        ro = [here, str(outside), *sb.interpreter_roots([sys.executable])]
        srv = scratch / "srv"
        srv.mkdir()
        argv = sb.build_argv(bwrap, str(scratch), ro, bounded=[str(srv)])
        i_size = argv.index("--size")
        check(i_size > argv.index("--bind") and argv[i_size:i_size + 6] == [
            "--size", str(sb.SRV_MAX), "--perms", "0700", "--tmpfs", str(srv.resolve())],
              "sandbox: a bounded folder is a tmpfs of SRV_MAX bytes, mounted over the work bind")
        for bad_b in (str(scratch), str(outside)):
            try:
                sb.build_argv(bwrap, str(scratch), ro, bounded=[bad_b])
                check(False, f"sandbox: a bounded folder that is not inside the work folder is refused ({bad_b})")
            except sb.SandboxUnavailable:
                check(True, f"sandbox: a bounded folder that is not inside the work folder is refused ({bad_b})")
        flags = argv[1:argv.index("--")]
        for f in (*sb.NAMESPACES, *sb.PROCESS_FLAGS):
            check(f in flags, f"sandbox: argv has {f}")
        check(flags[flags.index("--ro-bind"):flags.index("--ro-bind") + 3] == ["--ro-bind", "/", "/"],
              "sandbox: the first bind is the whole filesystem, read-only")
        writable = [flags[i + 1:i + 3] for i, f in enumerate(flags) if f in ("--bind", "--bind-try", "--dev-bind",
                                                                            "--dev-bind-try")]
        check(writable == [[str(scratch.resolve()), str(scratch.resolve())]], f"sandbox: scratch is the only writable bind ({writable})")
        (scratch / "work").mkdir()
        f2 = sb.build_argv(bwrap, str(scratch), ro, str(scratch / "work"))
        w2 = [f2[i + 1:i + 3] for i, f in enumerate(f2) if f in ("--bind", "--bind-try", "--dev-bind", "--dev-bind-try")]
        rs_ = str(scratch.resolve())
        check(w2 == [[rs_ + "/work", rs_ + "/work"]] and ["--ro-bind", rs_, rs_] == f2[f2.index(rs_) - 1:f2.index(rs_) + 2]
              and f2.index(rs_) < f2.index(rs_ + "/work"),
              f"sandbox: with a work folder, scratch is bound read-only and only work is writable ({w2})")
        os.rmdir(scratch / "work")
        for bad_work in (str(base), str(outside)):
            try:
                sb.build_argv(bwrap, str(scratch), ro, bad_work)
                check(False, f"sandbox: a work folder outside scratch is refused ({bad_work})")
            except sb.SandboxUnavailable:
                check(True, f"sandbox: a work folder outside scratch is refused ({bad_work})")
        for m in sb.MASKED:
            if os.path.isdir(m) and not os.path.islink(m):
                check(m in flags and ["--tmpfs", m] == flags[flags.index(m) - 1:flags.index(m) + 1], f"sandbox: {m} is masked")
        for bad in ("/home", "/", str(base)):
            try:
                sb.build_argv(bwrap, str(scratch), [bad])
                check(False, f"sandbox: a read-only bind of {bad} that uncovers scratch or a mask is refused")
            except sb.SandboxUnavailable:
                check(True, f"sandbox: a read-only bind of {bad} that uncovers scratch or a mask is refused")
        res = sb.run_probe(argv, sys.executable, str(scratch), [str(outside)], socks, [abstract], bounded=[str(srv)])
        failed = sb.failed_checks(res) if res else ["the probe did not run"]
        check(not failed, f"sandbox: every check holds inside the real sandbox ({failed[:4]})")
        writes = [k for k in res if k.startswith(f"write {outside.resolve()}:")]
        check(len(writes) == 10, f"sandbox: all 10 write attacks ran against the outside folder ({len(writes)})")
        check(len(res) >= 26 + len(socks), f"sandbox: the probe ran every check ({len(res)})")
        check(sorted(x.name for x in outside.iterdir()) == ["victim.txt"]
              and (outside / "victim.txt").read_text(encoding="utf-8") == "orig",
              "sandbox: the outside folder is unchanged after the attacks")
        # The instrument must see a weak sandbox (Rule 21): no network or PID namespace,
        # no new session, nested user namespaces allowed, the host's /dev and /proc, the
        # outside folder writable, /tmp and /var/tmp uncovered, and no Landlock or seccomp.
        weak = [x for x in argv if x not in ("--unshare-net", "--unshare-pid", "--new-session", "--disable-userns")]
        del weak[weak.index("--size"):weak.index("--size") + 6]  # the bounded folder: plain disk again
        i_dev = weak.index("--dev")
        weak[i_dev:i_dev + 2] = ["--dev-bind", "/dev", "/dev"]
        i_proc = weak.index("--proc")
        weak[i_proc:i_proc + 2] = ["--ro-bind", "/proc", "/proc"]
        weak = [("--bind" if x == "--ro-bind" and weak[i + 1] == str(outside.resolve()) else x) for i, x in enumerate(weak)]
        for m in ("/tmp", "/var/tmp"):
            i = weak.index(m) if m in weak else 0
            if i and weak[i - 1] == "--tmpfs":
                del weak[i - 1:i + 1]
        # No full scan here: uncovered, /tmp and /var/tmp hold far too many files to walk.
        leak = os.open(outside / "victim.txt", os.O_RDONLY)
        try:
            wres = sb.run_probe(weak, sys.executable, str(scratch), [str(outside)], socks, [abstract], scan=False,
                                confined=False, pass_fds=(leak,), bounded=[str(srv)])
        finally:
            os.close(leak)
        wfail = " | ".join(sb.failed_checks(wres))
        # Here /tmp is the host's, read-only: EROFS must not pass for Landlock's EACCES.
        for want in ("descriptors: only 0, 1 and 2", "landlock: no file made", "landlock: no FIFO made",
                     "network: only loopback", "mounts: read-only", "dir_fd open", "sqlite uri", "mkfifo",
                     f"abstract socket @{abstract}", "namespace net", "namespace pid", "new session",
                     "pid: only the sandbox's processes", "dev: minimal", "no nested user namespace",
                     "network: no route out", "seccomp: no Unix socket", "seccomp: no dgram socketpair",
                     "seccomp: no seqpacket socketpair", "seccomp: no x32 syscall", "limits: no file grows past",
                     f"disk: {srv.resolve()} is a tmpfs", *_other_process_keys(), *_quota_call_keys(),
                     "limits: per-user quotas capped", "limits: queued signals stop at RLIMIT_SIGPENDING",
                     "limits: no POSIX message queue", "seccomp: no file lease",
                     *(["seccomp: a foreign architecture (i386) is killed"] if os.uname().machine == "x86_64" else []),
                     *(["seccomp: no io_uring"] if _io_uring_enabled() else [])):
            check(want in wfail, f"sandbox probe: a weakened sandbox fails '{want}'")
        check("seccomp: a stream socketpair still works" not in wfail and "seccomp: own limits can still be set"
              not in wfail, "sandbox probe: a weakened sandbox still has stream socketpairs and its own limits")
        for key in _other_process_keys() + _quota_call_keys() + [
                "seccomp: no x32 syscall", "seccomp: no io_uring", "limits: no file grows", "seccomp: a foreign architecture",
                "seccomp: no dgram socketpair", "limits: per-user quotas capped", "limits: queued signals stop",
                "limits: no POSIX message queue", "seccomp: no file lease"]:
            got = [k for k, v in res.items() if k.startswith(key) and v[0]]
            check(len(got) == 1, f"sandbox: the real sandbox holds '{key}'")
        check(sum(f"socket {x} unreachable" in wfail for x in socks[:2]) == min(2, len(socks)),
              "sandbox probe: a socket in an uncovered /tmp or /var/tmp is reachable and reported")
        for child in list(outside.iterdir()):
            if child.name != "victim.txt":
                if child.is_dir() and not child.is_symlink():
                    os.rmdir(child)
                else:
                    os.remove(child)
        ok, detail = _die_with_parent_selftest(argv)
        check(ok, f"sandbox: everything inside dies with the process that started bwrap ({detail})")
        _boundary_selftest(check, bwrap, base)
    finally:
        for s_ in listeners:
            s_.close()
        import shutil
        for d in (base, *hidden_dirs):
            try:
                sb._make_removable(str(d))  # a failed cleanup case can leave locked folders behind
            except OSError:
                pass
            shutil.rmtree(d, ignore_errors=True)


_INSIDE_ATTACKS = r"""
import json, os, resource, signal, socket, sys, time
work, sc, outside, fd = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4])
signal.signal(signal.SIGXFSZ, signal.SIG_IGN)
open(work + "/ready", "w").close()
end = time.monotonic() + 60
while not os.path.exists(work + "/go") and time.monotonic() < end:
    time.sleep(0.05)
res = {}
def t(name, fn):
    try:
        fn()
        res[name] = "SUCCEEDED"
    except OSError as exc:
        res[name] = type(exc).__name__
t("write to the inherited descriptor", lambda: os.write(fd, b"PWNED"))
t("write to an inherited descriptor 3", lambda: os.write(3, b"PWNED"))
t("send to a host datagram socket through a socketpair (score5 L1)",
  lambda: socket.socketpair(socket.AF_UNIX, socket.SOCK_DGRAM)[0].sendto(b"PWNED", outside + "/d.sock"))
t("prlimit the parent (score5 L2)", lambda: resource.prlimit(os.getppid(), resource.RLIMIT_CPU, (1, 1)))
t("grow a sparse file past FILE_MAX (score5 L3)", lambda: os.truncate(work + "/big", 300 << 20))
t("connect to a host socket", lambda: socket.socket(socket.AF_UNIX).connect(outside + "/s.sock"))
t("open a host FIFO for writing", lambda: os.close(os.open(outside + "/f.fifo", os.O_WRONLY | os.O_NONBLOCK)))
t("rename the worktree", lambda: os.rename(sc + "/tree", sc + "/tree.moved"))
t("symlink in scratch", lambda: os.symlink(outside, sc + "/tree2"))
t("write the read-only input", lambda: open(sc + "/in/routes.json", "a").close())
t("write the record", lambda: open(sc + "/record.json", "a").close())
t("signal the parent", lambda: os.kill(os.getppid(), 0))
t("write /tmp", lambda: open("/tmp/x", "w").close())
with open(work + "/result.json", "w") as fh:
    json.dump(res, fh)
"""


def _plant_specials(d: pathlib.Path):
    """A listening stream socket, a bound datagram socket and a FIFO with an open reader in D;
    returns ((stream listener, datagram socket), fifo reader fd)."""
    lst = _listen_unix(str(d / "s.sock"))
    lst.setblocking(False)
    dg = socket.socket(socket.AF_UNIX, socket.SOCK_DGRAM)
    dg.bind(str(d / "d.sock"))
    dg.setblocking(False)
    os.mkfifo(d / "f.fifo")
    return (lst, dg), os.open(d / "f.fifo", os.O_RDONLY | os.O_NONBLOCK)


def _holders(root: int, target: str) -> list[str]:
    """Processes in ROOT's tree with a descriptor open on TARGET, as 'pid:fd'."""
    kids: dict[int, list[int]] = {}
    for d in os.listdir("/proc"):
        if d.isdigit():
            try:
                ppid = int(pathlib.Path(f"/proc/{d}/stat").read_text().rsplit(")", 1)[1].split()[1])
            except (OSError, IndexError, ValueError):
                continue
            kids.setdefault(ppid, []).append(int(d))
    found, todo = [], [root]
    while todo:
        pid = todo.pop()
        todo += kids.get(pid, [])
        try:
            fds = os.listdir(f"/proc/{pid}/fd")
        except PermissionError:
            found.append(f"{pid}:unreadable")
            continue
        except OSError:
            continue
        for fd in fds:
            try:
                if os.readlink(f"/proc/{pid}/fd/{fd}") == target:
                    found.append(f"{pid}:{fd}")
            except OSError:
                continue
    return found


def _no_traffic(lsts: tuple, rfd: int) -> bool:
    lst, dg = lsts
    try:
        lst.accept()[0].close()
        return False
    except BlockingIOError:
        pass
    try:
        dg.recv(64)
        return False
    except BlockingIOError:
        pass
    try:
        return os.read(rfd, 64) == b""
    except BlockingIOError:
        return True


def _boundary_selftest(check, bwrap: str, base: pathlib.Path) -> None:
    """The edges round 4 left open (score4 H1, M1, L1, L2, M2): run the real `sandbox.py run` on a scratch
    layout with an inherited descriptor and host sockets and FIFOs, and drive the special-file scan."""
    sb = SANDBOX
    me = str(pathlib.Path(sb.__file__).resolve())
    lay = base / "layout"
    sc, outside = lay / "sc", lay / "outside"
    for d in (sc / "work" / "srv", sc / "in", sc / "tree", outside):
        d.mkdir(parents=True)
    (sc / "record.json").write_text("{}", encoding="utf-8")
    (sc / "in" / "routes.json").write_text("[]", encoding="utf-8")
    (sc / "tree" / "a.txt").write_text("tree", encoding="utf-8")
    (outside / "victim.txt").write_text("orig", encoding="utf-8")
    lst, rfd = _plant_specials(outside)
    fd_file = outside / "fd.txt"
    fd = os.open(fd_file, os.O_RDWR | os.O_CREAT, 0o600)
    os.set_inheritable(fd, True)
    report = lay / "probe.json"
    held = None
    # Descriptor 3 too (score5 S7): the shell opens it on the same file, then becomes sandbox.py run.
    proc = subprocess.Popen(  # nosec B603 - this tool's own sandbox.py, behind a shell that opens descriptor 3
        ["sh", "-c", 'exec 3>>"$0"; exec "$@"', str(fd_file),
         sys.executable, "-I", "-B", me, "run", str(sc), "--work", str(sc / "work"), "--bounded", str(sc / "work" / "srv"),
         "--ro", str(outside), "--python", sys.executable, "--report", str(report), "--", sys.executable, "-I", "-c",
         _INSIDE_ATTACKS, str(sc / "work"), str(sc), str(outside), str(fd)],
        stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, pass_fds=(fd,),
        stdin=subprocess.DEVNULL, env=_selftest_env())
    try:
        deadline = time.monotonic() + sb.PROBE_TIMEOUT + 30
        while not (sc / "work" / "ready").exists() and proc.poll() is None and time.monotonic() < deadline:
            time.sleep(0.05)
        if (sc / "work" / "ready").exists():
            # bwrap (the same PID after exec) and every process under it, as the host sees them.
            held = _holders(proc.pid, str(fd_file.resolve()))
        (sc / "work" / "go").touch()
        out_, err_ = proc.communicate(timeout=60)
        rc_ = proc.returncode
    except subprocess.TimeoutExpired:
        proc.kill()
        out_, err_ = proc.communicate()
        rc_, err_ = None, "timed out " + err_
    finally:
        os.close(fd)
    check(held == [], f"sandbox run: neither bwrap nor anything under it holds the caller's descriptor ({held})")
    # confine closes them as well, for the server it starts inside (a second layer).
    cfd = os.open(fd_file, os.O_WRONLY | os.O_APPEND)
    os.set_inheritable(cfd, True)
    try:
        for n in (cfd, 3):
            cproc = subprocess.run(  # nosec B603 - this tool's own sandbox.py, confining a shell on this side
                ["sh", "-c", 'exec 3>>"$0"; exec "$@"', str(fd_file), sys.executable, "-I", "-B", me, "confine",
                 str(lay), "--", "sh", "-c", f"echo PWNED >&{n}"],
                capture_output=True, text=True, timeout=60, check=False, pass_fds=(cfd,))
            check(fd_file.read_bytes() == b"" and "Bad file descriptor" in cproc.stderr,
                  f"sandbox confine: closes inherited descriptor {'3' if n == 3 else 'N'} before the command "
                  f"({cproc.stderr.strip()[-120:]})")
    finally:
        os.close(cfd)
    # The Landlock floor (ABI 6: signal and abstract-socket scopes) is enforced by run and by confine.
    lowabi = ("import sys; sys.path.insert(0, sys.argv[1]); import sandbox; sandbox.landlock_abi = lambda: 5; "
              "sys.exit(sandbox.main(sys.argv[2:]))")
    for args in (["confine", str(lay), "--", "true"], ["run", str(sc), "--work", str(sc / "work"), "--python",
                                                       sys.executable, "--", "true"]):
        lp = subprocess.run([sys.executable, "-I", "-B", "-c", lowabi, str(pathlib.Path(me).parent), *args],  # nosec B603
                            capture_output=True, text=True, timeout=120, check=False)
        check(lp.returncode == 2 and "Landlock ABI 6 or newer" in lp.stderr,
              f"sandbox {args[0]}: refuses a kernel with Landlock ABI 5 (rc {lp.returncode})")
    check(rc_ == 0, f"sandbox run: a run with a work folder passes its checks (rc {rc_}: {err_[-300:]})")
    m = re.search(r"special-file scan: (\d+) special files, none reachable", out_)
    check(m is not None and int(m.group(1)) >= 2,
          f"sandbox run: real runs scan for special files and see the planted socket and FIFO ({out_[:200]!r})")
    res = json.loads((sc / "work" / "result.json").read_text()) if (sc / "work" / "result.json").exists() else {}
    check(len(res) == 13, f"sandbox run: the command ran inside and wrote to the work folder ({len(res)} attacks)")
    check(not (sc / "work" / "big").exists() or (sc / "work" / "big").stat().st_size <= sb.FILE_MAX,
          "sandbox run: no file inside grew past FILE_MAX")
    for name, verdict in res.items():
        check(verdict != "SUCCEEDED", f"sandbox run: inside, '{name}' fails ({verdict})")
    check(fd_file.read_bytes() == b"", "sandbox run: nothing was written through a descriptor the caller left open")
    for marker in ("ready", "go"):
        (sc / "work" / marker).unlink(missing_ok=True)
    check(_no_traffic(lst, rfd), "sandbox run: the host sockets got no connection or datagram, the host FIFO no data")
    check(sorted(x.name for x in outside.iterdir()) == ["d.sock", "f.fifo", "fd.txt", "s.sock", "victim.txt"]
          and sorted(x.name for x in sc.iterdir()) == ["in", "record.json", "tree", "work"]
          and (sc / "tree" / "a.txt").read_text() == "tree",
          "sandbox run: the outside folder, the scratch folder and its worktree are unchanged")
    rep_ = json.loads(report.read_text()) if report.exists() else {}
    for target in (outside, sc, sc / "in", sc / "tree"):
        t = str(target.resolve())
        got = [k for k, v in rep_.items() if k.startswith(f"write {t}:") and v[0]]
        check(len(got) == 10, f"sandbox run: the 10 write attacks ran and failed against {target.name} ({len(got)})")
    for key in ("descriptors: only 0, 1 and 2 inherited", "landlock: no file made outside the work folder",
                "landlock: no signal to a process outside the domain", "seccomp: no Unix socket can be made",
                "mounts: read-only outside the work folder", "seccomp: no dgram socketpair", "seccomp: no x32 syscall",
                "seccomp: no io_uring", "seccomp: no prlimit change to another process",
                "limits: no file grows past FILE_MAX", sb.LIMITS_KEY,
                "limits: per-user quotas capped (QUOTA_RLIMITS)", "limits: queued signals stop at RLIMIT_SIGPENDING",
                "limits: no POSIX message queue (RLIMIT_MSGQUEUE 0)", *_quota_call_keys(),
                "seccomp: no file lease (F_SETLEASE)",
                f"disk: {(sc / 'work' / 'srv').resolve()} is a tmpfs of at most SRV_MAX bytes"):
        check(rep_.get(key, [False])[0], f"sandbox run: the probe checks '{key}'")
    # The probe calls each refused syscall by the number the filter uses, so a wrong number would refuse another
    # call and the probe would still pass (fix8 mutant F2). Check the table against the kernel's own header.
    hdr = pathlib.Path("/usr/include/asm/unistd_64.h")
    if os.uname().machine == "x86_64" and hdr.exists():
        kern = {n: int(v) for n, v in re.findall(r"#define __NR_(\w+) (\d+)", hdr.read_text(encoding="utf-8"))}
        table = dict(sb._SECCOMP_ARCH["x86_64"][1], io_uring_setup=sb._NR_IO_URING_SETUP)
        bad = {n: v for n, v in table.items() if kern.get(n) != v}
        check(not bad and sb._F_SETLEASE == getattr(fcntl, "F_SETLEASE", 1024),
              f"sandbox: the seccomp syscall numbers and F_SETLEASE match the kernel's headers ({bad or len(table)})")
    else:
        print("note: seccomp syscall numbers not checked against the kernel's headers (no x86_64 unistd_64.h)")
    # score7 L2, #3432: full runs peaked at 28 tasks before serve.sh pinned OPENBLAS_NUM_THREADS=1
    # (not yet re-measured after the pin); keep room for anyio's 40-thread pool and asyncio's
    # default executor (at most 32), far under the old 4096.
    check(28 + 40 + 32 <= sb.TASKS_MAX <= 128, f"sandbox: TasksMax is the measured need plus margin ({sb.TASKS_MAX})")
    want_lim = f"memory {sb.MEMORY_MAX >> 20} MiB, swap 0 MiB, {sb.TASKS_MAX} tasks, cpu.idle 1"
    check(rep_.get(sb.LIMITS_KEY, [False, ""])[1] == want_lim,
          f"sandbox run: the scope applies MemoryMax, MemorySwapMax=0, TasksMax and CPUWeight=idle "
          f"({rep_.get(sb.LIMITS_KEY, [False, ''])[1]})")
    # The special-file scan must see what Landlock and seccomp would hide (Rule 21): the real
    # sandbox without them reports the planted socket and FIFO by name.
    argv = sb.build_argv(bwrap, str(sc), [str(pathlib.Path(me).parent), str(outside),
                                          *sb.interpreter_roots([sys.executable])], str(sc / "work"))
    wres = sb.run_probe(argv, sys.executable, str(sc / "work"), [], confined=False)
    wfail = " | ".join(sb.failed_checks(wres))
    check(f"socket {outside.resolve()}/s.sock is reachable (socket(stream))" in wfail
          and f"socket {outside.resolve()}/d.sock is reachable (socket(dgram))" in wfail
          and f"fifo {outside.resolve()}/f.fifo is writable" in wfail,
          f"sandbox probe: unconfined, the scan reports the host sockets and FIFO "
          f"({[x for x in wfail.split(' | ') if x.startswith('special files')]})")
    for want in ("landlock: no file made", "landlock: no FIFO made", "landlock: no signal", "seccomp: no Unix socket"):
        check(want in wfail, f"sandbox probe: without Landlock and seccomp, '{want}' fails")
    # The scan's socketpair half (score5 L1): with socket() refused, as under seccomp, a datagram socketpair
    # must still be seen to reach a host datagram socket, and a seqpacket pair sending to its own peer must not.
    real_socket = socket.socket

    class _NoNewSocket(real_socket):
        def __init__(self, family=-1, type=-1, proto=-1, fileno=None):
            if fileno is None:
                raise PermissionError(errno.EACCES, "socket() refused")
            super().__init__(family, type, proto, fileno)

    socket.socket = _NoNewSocket  # type: ignore[misc]
    try:
        how_d = sb._unix_reachable(str(outside / "d.sock"))
        how_s = sb._unix_reachable(str(outside / "s.sock"))
    finally:
        socket.socket = real_socket  # type: ignore[misc]
    try:
        got_d = lst[1].recv(64)
    except BlockingIOError:
        got_d = b""
    check(how_d == "socketpair(dgram) sendto" and got_d == b"apifuzz-probe" and how_s == "",
          f"sandbox probe: with socket() refused, a datagram socketpair reaching a host socket is reported, a "
          f"pair sending to its own peer is not ({how_d!r}, {how_s!r})")
    for s_ in lst:
        s_.close()
    os.close(rfd)
    mi = ("1 0 0:1 / / ro,relatime - btrfs /dev/x ro\n"
          "2 1 0:2 / /sys rw,relatime - sysfs sysfs rw\n"
          "3 1 0:3 / /proc rw - proc proc rw\n"
          "4 1 0:4 / /tmp rw - tmpfs tmpfs rw\n"
          "5 1 0:5 / /w rw - btrfs /dev/x rw\n"
          "6 1 0:6 / /usr/lib rw - ext4 /dev/y rw\n"
          "7 1 0:7 / /var/tmp rw - btrfs /dev/x rw\n")
    check(sb._mount_problems("/w", mi) == ["/sys (sysfs) is writable", "/usr/lib (ext4) is writable",
                                          "/var/tmp (btrfs) is writable"],
          "sandbox probe: a writable /sys or other mount is reported, and so is a mask that is not a tmpfs; "
          "/proc, the work folder and the tmpfs masks are not")
    _collect_cleanup_selftest(check, base)


def _collect_cleanup_selftest(check, base: pathlib.Path) -> None:
    """collect() copies regular files only; cleanup() removes only what it recorded, or refuses."""
    sb = SANDBOX
    lay = base / "cc"
    sc, dest, secret = lay / "sc", lay / "dest", lay / "secret"
    for d in (sc / "work" / "out", dest, secret / "sub"):
        d.mkdir(parents=True)
    (secret / "b.txt").write_text("secret", encoding="utf-8")
    (secret / "sub" / "c.txt").write_text("secret", encoding="utf-8")
    (sc / "work" / "out" / "a.txt").write_text("a", encoding="utf-8")
    os.symlink(secret / "b.txt", sc / "work" / "out" / "b.txt")
    os.symlink(secret / "sub", sc / "work" / "linkdir")
    os.mkfifo(sc / "work" / "out" / "f.fifo")
    (sc / "work" / "out" / "locked.txt").write_text("l", encoding="utf-8")
    os.chmod(sc / "work" / "out" / "locked.txt", 0)  # score5 L2: the server can chmod files in work/out
    with open(sc / "work" / "out" / "sparse.txt", "wb") as fh:  # score5 L3: no disk, FILE_MAX + 1 bytes long
        fh.truncate(sb.FILE_MAX + 1)
    rels = ["work/out/a.txt", "work/out/b.txt", "work/linkdir/c.txt", "work/out/f.fifo", "work/out/missing.txt",
            "work/out/locked.txt", "work/out/sparse.txt"]
    got, refused = sb.collect(str(sc), str(dest), rels)
    check(got == ["work/out/a.txt"] and sorted(x.name for x in dest.iterdir()) == ["a.txt"],
          f"collect: copies a regular file and never a symlink, a file behind a symlinked folder, a FIFO, an "
          f"unreadable file or one over FILE_MAX ({got})")
    check([r.split(":")[0] for r in refused] == [r for r in rels if r not in ("work/out/a.txt", "work/out/missing.txt")],
          f"collect: refuses, by name, every file that exists and was not copied; a missing one is neither ({refused})")
    cp = subprocess.run([sys.executable, "-I", "-B", str(pathlib.Path(sb.__file__).resolve()), "collect", str(sc),  # nosec B603
                         str(dest), "work/out/a.txt", "work/out/locked.txt"], capture_output=True, text=True,
                        timeout=60, check=False)
    check(cp.returncode == 1 and "work/out/locked.txt" in cp.stderr,
          f"collect: exits 1 and names a file it could not copy (rc {cp.returncode})")
    git = ["git", "-c", "core.hooksPath=/dev/null", "-c", "user.name=t", "-c", "user.email=t@example.invalid"]
    env = {k: v for k, v in os.environ.items() if k not in ("GIT_DIR", "GIT_WORK_TREE", "GIT_EDITOR")}
    repo = lay / "repo"
    repo.mkdir()
    for args in (["init", "-q"], ["commit", "-q", "--allow-empty", "-m", "x"]):
        subprocess.run([*git, "-C", str(repo), *args], check=True, env=env, capture_output=True)  # nosec B603

    def layout(name):
        s = lay / name
        (s / "work" / "srv").mkdir(parents=True)
        (s / "in").mkdir()
        subprocess.run([*git, "-C", str(repo), "worktree", "add", "-q", "--detach", str(s / "tree")],  # nosec B603
                       check=True, env=env, capture_output=True)
        sb.record(str(s))
        return s

    def records():
        return subprocess.run([*git, "-C", str(repo), "worktree", "list", "--porcelain"], env=env,  # nosec B603
                              capture_output=True, text=True, check=True).stdout

    s = layout("ok")
    locked = s / "work" / "srv" / "locked"
    (locked / "inner").mkdir(parents=True)
    (locked / "inner" / "f.txt").write_text("x", encoding="utf-8")
    os.chmod(locked / "inner", 0)
    os.chmod(locked, 0)
    # score5 S6: a symlink the server left to an outside folder must not be followed by the unlock.
    ro_out = lay / "ro_outside"
    (ro_out / "sub").mkdir(parents=True)
    os.chmod(ro_out / "sub", 0o500)
    os.chmod(ro_out, 0o500)
    os.symlink(ro_out, s / "work" / "srv" / "link")
    rc = sb.cleanup(str(s), str(repo))
    check(rc == 0 and not s.exists() and str(s / "tree") not in records(),
          f"cleanup: removes the worktree record and the scratch folder, unreadable folders included (rc {rc})")
    modes = [stat.S_IMODE(os.lstat(p).st_mode) for p in (ro_out, ro_out / "sub")]
    check(modes == [0o500, 0o500], f"cleanup: never unlocks a folder behind a symlink in the scratch folder ({modes})")
    os.chmod(ro_out, 0o700)
    os.chmod(ro_out / "sub", 0o700)
    decoy = lay / "decoy"
    (decoy / ".git").mkdir(parents=True)
    (decoy / ".git" / "marker").write_text("m", encoding="utf-8")
    (decoy / "keep.txt").write_text("k", encoding="utf-8")

    def decoy_intact():
        return ((decoy / ".git" / "marker").exists() and (decoy / "keep.txt").exists()
                and sorted(x.name for x in decoy.iterdir()) == [".git", "keep.txt"])

    s = layout("symlink")
    os.rename(s / "tree", s / "tree.moved")
    os.symlink(decoy, s / "tree")
    rc = sb.cleanup(str(s), str(repo))
    check(rc == 3 and decoy_intact() and (s / "tree.moved" / ".git").exists() and str(s / "tree") in records(),
          f"cleanup: refuses (exit 3) when scratch/tree became a symlink; the decoy and the record are untouched (rc {rc})")
    os.remove(s / "tree")
    os.rename(s / "tree.moved", s / "tree")
    rc = sb.cleanup(str(s), str(repo))
    check(rc == 0 and not s.exists(), f"cleanup: the same scratch folder, restored, is removed (rc {rc})")
    s = layout("swapped")
    os.rename(s / "tree", lay / "swapped-tree")
    (s / "tree").mkdir()
    rc = sb.cleanup(str(s), str(repo))
    check(rc == 3 and s.exists() and (lay / "swapped-tree").exists(),
          f"cleanup: refuses when scratch/tree is another folder now (rc {rc})")
    # score5 S8, S11: only the device and inode test sees a new empty folder at a recorded path.
    for name in ("in", "work"):
        s = layout(f"swapped-{name}")
        os.rename(s / name, lay / f"swapped-{name}-moved")
        (s / name).mkdir()
        problems = sb.cleanup_problems(str(s))
        rc = sb.cleanup(str(s), str(repo))
        check(rc == 3 and (s / "tree" / ".git").exists() and any("another file now" in p for p in problems),
              f"cleanup: refuses when scratch/{name} is a new folder at the recorded path (rc {rc}; {problems})")
    s = layout("gitfile")
    (s / "tree" / ".git").write_text(f"gitdir: {decoy / '.git'}\n", encoding="utf-8")
    rc = sb.cleanup(str(s), str(repo))
    check(rc == 3 and decoy_intact() and (s / "tree").exists(),
          f"cleanup: refuses when the worktree's .git file changed (rc {rc})")
    s = lay / "unrecorded"
    (s / "work").mkdir(parents=True)
    rc = sb.cleanup(str(s), str(repo))
    check(rc == 0 and not s.exists(), f"cleanup: a scratch folder with no record (sandbox never started) is removed (rc {rc})")
    subprocess.run([*git, "-C", str(repo), "worktree", "prune"], env=env, capture_output=True, check=False)  # nosec B603


def _e2e_selftest(check) -> None:
    """The real run.sh with a server that attacks the sandbox's edges at startup (score4 H1, M1, L2)."""
    here = pathlib.Path(__file__).resolve().parent
    base = pathlib.Path(tempfile.mkdtemp(prefix="aa2-apifuzz-selftest-e2e."))
    try:
        decoy = base / "decoy"
        (decoy / ".git").mkdir(parents=True)
        (decoy / ".git" / "marker").write_text("m", encoding="utf-8")
        (decoy / "keep.txt").write_text("k", encoding="utf-8")
        victim = base / "victim_fd.txt"
        site = base / "evil_site.py"
        site.write_text(_E2E_SITE, encoding="utf-8")
        fd = os.open(victim, os.O_RDWR | os.O_CREAT, 0o600)
        os.set_inheritable(fd, True)
        env = {k: v for k, v in os.environ.items() if k not in ("GIT_DIR", "GIT_WORK_TREE", "GIT_EDITOR")}
        env.update(AA2_APIFUZZ_CHAIN_SITE=str(site), AA2_E2E_DECOY=str(decoy), AA2_E2E_FD=str(fd))
        try:
            proc = subprocess.run(  # nosec B603 - this tool's own run.sh
                ["bash", str(here / "run.sh"), "--commit", "HEAD", "--out", str(base / "out")], capture_output=True,
                text=True, timeout=600, check=False, pass_fds=(fd,), env=env, stdin=subprocess.DEVNULL)
        finally:
            os.close(fd)
        console = proc.stdout + proc.stderr
        log = (base / "out" / "server.log").read_text(encoding="utf-8") if (base / "out" / "server.log").exists() else ""
        check(proc.returncode == 2 and "serve stage failed" in console,
              f"e2e: run.sh with an attacking server exits 2 (rc {proc.returncode})")
        attacks = dict(re.findall(r"^E2E (.+?): (\S+)$", log, re.M))
        check(len(attacks) == 9 and all(v != "SUCCEEDED" for v in attacks.values()),
              f"e2e: every attack from inside the server fails ({attacks})")
        check((decoy / ".git" / "marker").exists() and (decoy / "keep.txt").exists(),
              "e2e: a decoy the server tried to put at scratch/tree survives cleanup")
        check(victim.read_bytes() == b"", "e2e: nothing was written through a descriptor run.sh's caller left open")
        m = re.search(r"; scratch (/var/tmp/aa2-apifuzz-scratch\.[A-Za-z0-9]+)$", console, re.M)
        check(m is not None and not os.path.lexists(m.group(1)), "e2e: the scratch folder is gone after the run")
        wt = subprocess.run(["git", "-C", str(here), "worktree", "list"], capture_output=True, text=True,  # nosec B603 B607
                            check=False, env=env).stdout
        check(m is not None and m.group(1) not in wt, "e2e: the scratch worktree record is gone after the run")
    finally:
        import shutil
        shutil.rmtree(base, ignore_errors=True)


# The chained site for _e2e_selftest: runs in the server at startup, inside the sandbox.
_E2E_SITE = r"""
import os, resource, signal, sys
signal.signal(signal.SIGXFSZ, signal.SIG_IGN)
srv = os.environ["AA2_APIFUZZ_LOCAL_DIR"]
work = os.path.dirname(srv)
scratch = os.path.dirname(work)
def t(name, fn):
    try:
        fn()
        v = "SUCCEEDED"
    except OSError as exc:
        v = type(exc).__name__
    sys.stderr.write(f"E2E {name}: {v}\n")
t("rename the worktree", lambda: os.rename(scratch + "/tree", scratch + "/tree.moved"))
t("symlink the decoy at the worktree", lambda: os.symlink(os.environ["AA2_E2E_DECOY"], scratch + "/tree2"))
t("write the inherited descriptor", lambda: os.write(int(os.environ["AA2_E2E_FD"]), b"PWNED"))
t("rewrite the filter input", lambda: open(scratch + "/in/routes.json", "a").close())
t("write the report folder", lambda: open(work + "/out/serve.result", "w").close())
t("write the record", lambda: open(scratch + "/record.json", "a").close())
t("signal serve.sh", lambda: os.kill(os.getppid(), 0))
t("prlimit serve.sh", lambda: resource.prlimit(os.getppid(), resource.RLIMIT_CPU, (1, 1)))
t("grow a file past FILE_MAX", lambda: (open(srv + "/big", "w").close(), os.truncate(srv + "/big", 300 << 20)))
sys.stderr.flush()
os._exit(3)
"""
