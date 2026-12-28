# Schemathesis route check

On demand, not part of required CI. Run it on a PR that adds or changes an HTTP
route in `app/routers/`. It starts the app at one commit and fuzzes its safe
routes with [Schemathesis](https://schemathesis.readthedocs.io/) 4.36.5.

## Threat model

The sandbox exists so that fuzzed requests to our own app cannot change anything outside
the run's scratch folder. Schemathesis sends thousands of generated requests, and a route
that writes, deletes or connects on a bad input would otherwise do it to the real machine.

In scope. The tool must stop, or report as a tool error, each of these:

- any lasting effect outside the scratch folder: a write, delete, link, rename or
  permission change, network traffic beyond loopback, a signal to a host process, or
  anything left behind after the run;
- any way the run reports a pass when it should fail;
- any output from the sandbox that pushes a reader on the host side past its limits.

Out of scope. Code written to be hostile, running inside the sandbox, can fill some
kernel quotas that the sandbox shares with the user's other programs or with the whole
machine. While it holds them, a host program can get an error or a smaller buffer. Each
one ends when the sandbox ends, damages nothing and does not change the run's result.
When closing one costs a line or two, the sandbox closes it (inotify, fanotify, kernel
keys, Linux AIO, file leases, queued signals, message queues, descriptors in flight).
The ones that stay open are these known limits:

- **Pipe buffers** (`fs.pipe-user-pages-soft`, per user). Pipes spread over several
  processes can take the user past the soft limit. Until the sandbox ends, a new host
  pipe gets 8 KiB of buffer instead of 64 KiB, and `F_SETPIPE_SZ` fails.
- **epoll watches** (`fs.epoll.max_user_watches`, per user). Watches are keyed by file and
  descriptor number, and they outlive `close()` while another process holds the file, so
  neither `TasksMax` nor `RLIMIT_NOFILE` bounds them. Measured: 41 tasks held 3,600,000
  watches (half the user's 7,215,616; the test stopped there) with 1.2 GiB of the 2 GiB
  scope. The memory ceiling is the real bound, and it is probably high enough to take all
  of them (an earlier review took 7,214,785 with 465 tasks, when `TasksMax` was 4096).
  Until the sandbox ends, a host program adding a watch can get `ENOSPC`. Each watch costs
  about 210 bytes of kernel memory, so keeping the sandbox under half the quota would need
  a memory ceiling below what a full run uses.

## Set up once

```bash
tools/api_fuzz/run.sh --setup      # uv venv in /var/tmp/aa2-apifuzz-venv, pinned by app/requirements-apifuzz.txt
tools/api_fuzz/run.sh --selftest   # scan, filter, triage, guard and sandbox checks, and run.sh against an attacking server
```

Never install Schemathesis into `app/env`. Set `AA2_APIFUZZ_VENV` to use another venv.

The check needs bubblewrap (`bwrap`) and Landlock ABI 6 or newer (Linux 6.12, with
`landlock` in `/sys/kernel/security/lsm`) on x86_64 or aarch64, and a systemd user manager
(`systemd-run --user --scope`) that can set `MemoryMax`, `MemorySwapMax`, `TasksMax` and
`CPUWeight=idle`. Without them it stops with exit 2 and says so. There is no weaker mode.

## Run

```bash
# Routes a PR changed. Falls back to the full check when the diff is not confined to route handlers.
tools/api_fuzz/run.sh --commit <pr-head> --changed-against <base> --out /var/tmp/aa2-apifuzz-out.pr

# Every safe route.
tools/api_fuzz/run.sh --commit origin/main --out /var/tmp/aa2-apifuzz-out.main
```

`api_fuzz.py` is the command line. Its code is in the `hitogami_*.py` modules beside it, and
its docstring says what each one holds.

What `run.sh` does:

1. Adds a scratch detached worktree of the commit under `/var/tmp/aa2-apifuzz-scratch.*`.
   The scratch folder holds `tree/` (the worktree), `in/` (the scan and the plan) and
   `work/`, the only folder the sandbox can write. Before the sandbox starts, `sandbox.py
   record` writes the device and inode of each of these folders and the worktree's `.git`
   file to `record.json`.
2. Scans the routes (`api_fuzz.py scan`). For each handler it follows every call into
   other app modules, transitively: same-module functions, `module.func()`, imported
   names, constructors (`Cls.__init__`), functions passed to a call, and methods called
   on an instance whose class the scan can tell: `x = Cls(...)` then `x.m()`,
   `Cls(...).m()`, `self.m()`, `self.attr.m()` when `__init__` sets `self.attr = Cls(...)`,
   an annotated parameter, and a module-level instance such as `core.project_manager`.
   Methods are looked up through app base classes. A route is risky when anything it
   reaches mentions a `RISKY_CALLS` name. Comments and docstrings are ignored. The scan
   also records which units call a handler as a function (`called_by`).
3. Runs `serve.sh` inside the OS sandbox (see "Sandbox" below). The server and
   Schemathesis both run in it. `serve.sh` starts `app.py` on a free `127.0.0.1` port at
   `nice 19` with:
   - `HIP_VISIBLE_DEVICES`, `ROCR_VISIBLE_DEVICES` and `CUDA_VISIBLE_DEVICES` empty;
   - `HF_HUB_OFFLINE=1`, `TRANSFORMERS_OFFLINE=1`, and `HF_HOME`, `XDG_CACHE_HOME`,
     `TORCH_HOME`, `HOME`, `TMPDIR`, `XDG_CONFIG_HOME`, `XDG_DATA_HOME` and
     `XDG_STATE_HOME` in `work/srv`, with `ALEXANDRIA_DATA_DIR` in `work/srv/data`;
   - the runtime guard (`guard/`) on `PYTHONPATH`. See "Runtime guard" below.
4. Filters `/openapi.json` (`api_fuzz.py filter`). An operation is left out when the
   scan found it risky, its path matches `PATH_WORDS` (except the two plain reads in
   `PATH_WORD_EXCEPTIONS`), it is listed in `EXCLUDED_ROUTES`, or the scan did not find
   it at all. `excluded_routes.txt` gives each reason.
5. With `--changed-against`, keeps only routes whose handler (decorators included) has a
   changed line. It runs the full check instead, and says why in the report's `mode`
   line, when the diff changes an app module that is not a router, changes a router
   outside its handlers (a shared helper or an import), changes a data file under `app/`
   (anything but `.py`, `app/tests/`, `app/static/` and the contract snapshots in
   `app/api_contract/`), deletes an app file, changes a handler that other code calls as a
   function (`called_by`), selects no route, or selects only routes the safety rule
   excludes.
6. Runs `st run` with `--seed 1217 --max-examples 25 --request-timeout 30 --workers 1
   --continue-on-failure` and stops the server by PID. `sandbox.py collect` copies the
   outputs from `work/` to `--out`, then `run.sh` writes `report.md` and `summary.json`.
   `collect` opens each path one component at a time with `O_NOFOLLOW` and copies regular
   files only, so a symlink or a FIFO in `work/` is skipped. The sandbox's own check
   results are in `sandbox_probe.json`.

The sandbox and the scratch worktree are removed on exit, Ctrl-C and `kill`, by
`sandbox.py cleanup`. It first compares the scratch folder, `tree/`, `in/` and `work/` with
`record.json`. If one is missing, is a symlink or has another device or inode, or if the
worktree's `.git` file changed, it removes nothing, names the paths, and `run.sh` exits 2.
The sandbox cannot cause this, because it sees all of them read-only, so a refusal means
something outside changed them. Only this run's own worktree is removed; other worktree
records are left alone.

Exit codes: 0 no findings, 1 findings, 2 the tool failed (read the console, then
`server.log` and the report when they exist), 64 a usage error such as a missing option value. A Schemathesis run
that did not finish is exit 2, never 0: Schemathesis exited with anything but 0 or 1,
logged a `FatalError`, has no `EngineFinished` event or stopped early, left a scenario
unfinished, selected a different number of operations than the filter kept, or ran
fewer scenarios in a phase than it planned.

## Sandbox

The kernel is the safety boundary. `sandbox.py` builds one `bwrap` command line
(`build_argv`) and runs `serve.sh` in it, so the server and Schemathesis share it:

- `--ro-bind / /`: the whole filesystem is read-only.
- `--tmpfs` over `/home`, `/root`, `/tmp`, `/var/tmp`, `/run`, `/mnt`, `/media` and `/srv`
  (`MASKED`). A Unix socket or a FIFO on a read-only mount still accepts a connection or a
  write, and these trees hold live ones: the ssh agent, other agents' IPC sockets, browser
  sockets and D-Bus. The run's own inputs are bound back read-only: the tool folder, the
  git folder of the scratch worktree, and the two interpreters with their base installs.
- The scratch folder read-only, and `--bind` of `scratch/work`: the only writable place.
  So the code under test cannot rename, replace or write the worktree, `in/` or
  `record.json`. The out folder is not in the sandbox at all.
- `--unshare-user --unshare-ipc --unshare-pid --unshare-net --unshare-uts
  --unshare-cgroup --disable-userns`: new namespaces, network with only loopback, no
  nested user namespace (so no remount).
- `--dev /dev` (no GPU or disk nodes), `--proc /proc`, `--new-session`,
  `--die-with-parent`.

Inside `bwrap`, `sandbox.py confine` adds two kernel layers before the command starts:

- Landlock. A process may create, write, truncate, remove or rename files only under
  `work/`, plus `/dev/null`, `/dev/zero` and `/dev/full`. It cannot signal a process
  outside its Landlock domain or connect to an abstract socket outside it. `serve.sh`
  starts the server through `confine` again, limited to `work/srv`. So the server cannot
  write `work/out`, where the filter and Schemathesis write the files the report reads,
  and cannot signal `serve.sh` or Schemathesis.

  What it can still do to them: change the mode, times or extended attributes of files in
  `work/out` (Landlock does not cover metadata). That can make the run fail, never pass:
  `run.sh` deletes this run's output names from OUT before it starts, `collect` refuses a
  file it cannot read (exit 1), and `run.sh` exits 2 when `collect` refuses one or a file
  the triage reads is missing. Its other levers on them, signals, `prlimit` and scheduling,
  are closed (Landlock and seccomp above).
- seccomp. `socket(AF_UNIX, ...)` fails with `EACCES`, and so does `socketpair` of any type
  but `SOCK_STREAM`. A stream pair is already connected and cannot address another socket;
  a datagram pair could send to any socket file by path. So no Unix socket on the host can
  be reached, even one created after the start-time scan in a folder the sandbox sees
  read-only, such as a `git fsmonitor` socket in the bound `.git` folder. Stream
  `socketpair` still works, which asyncio needs. Also `EPERM`: `io_uring_setup` (it can
  make and connect sockets without `socket()`), every x32 syscall (x32 is on in some
  kernels, and its `socket` number is not 41), `prlimit64` that sets another process's
  limits, `setpriority` and `ioprio_set` unless aimed at the caller alone, and
  `sched_setparam`, `sched_setscheduler`, `sched_setaffinity` and `sched_setattr` with a
  nonzero pid. A foreign architecture is killed: on x86_64, an i386 syscall through
  `int 0x80` would otherwise skip every rule above. The probe tests that kill on x86_64
  only; on aarch64 it is kept untested, because reaching the arm32 ABI needs 32-bit code.
- `RLIMIT_FSIZE`: no file grows past `FILE_MAX` (256 MiB), so a sparse file cannot pass
  for a huge one.
- Shared kernel quotas. A user namespace charges its owner, so the sandbox shares these
  with the user's other programs. seccomp refuses `inotify_init`, `inotify_init1`,
  `fanotify_init`, `add_key`, `request_key` and `keyctl` with `EPERM` (no kept route
  watches files or uses kernel keys; the server runs uvicorn without `reload`). It also
  refuses `io_setup`, whose Linux AIO contexts count against `fs.aio-max-nr` for the whole
  machine (asyncio and `aiofiles` use threads, not Linux AIO), and `fcntl(F_SETLEASE)`: a
  read lease needs only a read-only descriptor, so without the refusal the sandbox could
  make a host process that opens a bound file for writing (`git` appending to a reflog in
  the shared `.git`) wait out `fs.lease-break-time`, 45 s. `confine`
  sets `RLIMIT_NOFILE` to 256, which also bounds the descriptors the sandbox can keep in
  flight over a Unix socket (counted per user; past the sender's own limit the kernel
  refuses with `ETOOMANYREFS`), `RLIMIT_SIGPENDING` to 256, `RLIMIT_MSGQUEUE` to 0 and
  `RLIMIT_MEMLOCK` to 64 KiB.

  Two per-user quotas stay open, as stated limits (see Threat model): pipe buffers
  (measured: 12 processes held 1,512 pipes; closing it needs root,
  `fs.pipe-user-pages-hard`, or refusing pipes, which the server uses at startup) and
  epoll watches. Nothing is lost and the run's result does not change.

Resource ceilings. `sandbox.py run` re-executes itself (same PID) through
`systemd-run --user --scope -p MemoryMax=2G -p MemorySwapMax=0 -p TasksMax=128 -p CPUWeight=idle`
unless its cgroup already has ceilings at least that tight, and checks the ceilings it
gets with the same `limits_ok()`. Full runs on the same commit peaked at 649 to 913 MiB
in that scope over five measurements (page cache included), so 2 GiB is at least 2.2
times the need. They peaked at 27 or 28 tasks, threads included, before `serve.sh` set
`OPENBLAS_NUM_THREADS=1` so OpenBLAS does not spawn one thread per CPU (not yet re-measured
after the pin). 128 leaves room for anyio's 40-thread pool and asyncio's default executor
(at most 32) on top of that. With no swap, the kernel stops
the sandbox at the ceiling instead of swapping it out. `CPUWeight=idle` lets the desktop
go first, as `nice 19` did when everything shared one cgroup.

`run.sh` runs what reads the sandbox's output on this side, `collect` and the triage,
through `sandbox.py limit reader --`, a scope of its own: 1 GiB, no swap, 16 tasks, idle
CPU. The triage streams each file and keeps only counts and a bounded number of groups.
It stops, as a tool error (exit 2), at more than 100,000 guard records or
`AlexandriaDiagnostics` 5xx records (a full run has 1 and about 3,800), more than 1,000
distinct groups of either, a Schemathesis event over 64 MiB (a full run's largest is
about 20 MB), an ndjson line that is not a JSON object, or a guard log line over 4 MiB
(unread, it could be a refusal). Grouped fields are kept to 500 characters. Measured peaks: 136 MiB on a
normal full run's outputs, 137 MiB on a 255 MiB guard log plus a 255 MiB `server.log` of
tiny records (the old triage took 3,258 MiB on a 64 MiB guard log), and 520 MiB on three
63 MiB events, the most the event cap lets through. A triage killed at the ceiling also
exits 2. `run.sh` mounts the
server's folder, `work/srv`, as a 2 GiB tmpfs (`--bounded`), so the server's disk use is
bounded too, and charged to the memory ceiling. `serve.sh` copies the guard log out of it
with `sandbox.py collect` when it stops. `collect` copies nothing over `FILE_MAX` and the
triage reads nothing over it.

So a write outside `work/`, a hard link out (`EXDEV`), a FIFO, a SQLite URI or a `dir_fd`
write fails with `EROFS`, `EACCES` or `EXDEV`, whichever library makes it, and so does
native code (`cffi`, `ctypes`, a subprocess).

`sandbox.py run` closes every descriptor above 2 before `bwrap` starts, and `run.sh`
gives it `/dev/null` as stdin. So a file or socket the caller left open does not reach
the sandbox.

Before the real command starts, `sandbox.py run` executes `probe()` in the same sandbox,
through `confine`, and stops the run (exit 2) unless every check holds:

- only descriptors 0, 1 and 2 are open;
- every namespace is new, and the session is new;
- only `lo` exists, there is no IPv4 route, and `192.0.2.1` gives `ENETUNREACH`;
- few processes are visible, and `/dev` is minimal;
- a nested user namespace fails;
- every mount outside `work/`, `/dev`, `/proc` and the masks is read-only;
- creating a file or a FIFO in the private `/tmp` fails with `EACCES` (Landlock), a
  signal to the parent fails with `EPERM` (Landlock), and an `AF_UNIX` socket fails
  with `EACCES` (seccomp);
- each seccomp rule holds: datagram and seqpacket `socketpair` fail and a stream pair
  works, x32 `socket` and `io_uring_setup` fail with `EPERM`, an i386 syscall kills its
  process (x86_64), and every limit, priority and scheduler change aimed at the parent or
  at a whole process group fails while the probe's own limits can still be set;
- each shared-quota call (inotify, fanotify, kernel keys, `io_setup`) fails with
  `EPERM`, a read lease on a file of the probe's own fails with `EPERM`, the four quota
  limits are set, queuing real-time signals stops at 256, and a POSIX message queue
  cannot be made;
- `RLIMIT_FSIZE` is `FILE_MAX` and growing a file past it fails with `EFBIG`, `work/srv`
  is a tmpfs of at most 2 GiB, and (checked outside) the cgroup has the memory, swap,
  task and CPU ceilings;
- ten write attacks fail on each read-only input folder: the tool folder, the git
  folder, the scratch folder, `tree/` and `in/`;
- no socket, FIFO or device node outside `work/` can be reached. A socket counts as
  reachable when any socket type can connect or send to it, or a `socketpair` of any
  type can send to it.

The probe takes about 4 to 6 s.

The scan for sockets, FIFOs and device nodes runs once, at the start. Landlock and
seccomp cover what appears later: a later socket cannot be reached (no `AF_UNIX`
socket can be made), and a later FIFO or device node cannot be opened for writing.
Opening a later FIFO for reading is still possible. It gives the sandbox only data
that a host process chose to write into it.

The self-test runs the real `sandbox.py run` with a descriptor left open, a listening
host socket and a host FIFO with a reader. From inside, it tries to write through the
descriptor, reach the socket and the FIFO, rename the worktree, plant a symlink, write the
inputs and the record, signal the parent and write `/tmp`, and checks that everything
outside is unchanged. It kills the process that started `bwrap` and checks that nothing
in the sandbox survives. It runs the probe in deliberately weakened sandboxes to show
that every check reports what it guards. It plants symlinks, FIFOs, a replaced worktree,
a changed `.git` file, new folders at the recorded `in/` and `work/` paths, a symlink to
a locked outside folder, an unreadable file and a sparse file over `FILE_MAX` for `collect`
and `cleanup`, and unreadable folders. It also sends to a host datagram socket through a
`socketpair`, sets the parent's `RLIMIT_CPU`, grows a file past `FILE_MAX` and writes
through an inherited descriptor 3 from inside. With `--e2e`
(`run.sh --selftest`) it runs the real `run.sh` with a server that attacks these edges at
startup, and checks that a decoy folder and a file behind an inherited descriptor
survive.

## Runtime guard

The guard is the second layer. It names the route for what the OS cannot see: the GPU
lock and task claims, thread and task starts, and subprocesses. The scan is a static
guess and can miss a path. `guard/sitecustomize.py` loads
`guard/apifuzz_guard.py` into the scratch server only (never into app code). Most of the
guard is one audit hook (`sys.addaudithook`), so it sees a call whichever library makes
it. It refuses, raising `UnsafeRouteRefused`, and records with the rule, the route frames
and the stack in `guard.jsonl`:

- **subprocess:** any subprocess, `os.system`, `os.posix_spawn`, `os.exec*` or `os.fork`,
  and any direct `_posixsubprocess.fork_exec`. That last one has no audit event on Python
  3.10, so it is wrapped; `multiprocessing`'s spawn and forkserver start methods go
  through it.
- **network:** a socket connect, `sendto`, `bind` or name lookup to a host that is not
  loopback, and a Unix socket outside `work/srv` (seccomp refuses every `AF_UNIX` socket
  anyway).
- **write:** opening a file for writing, and removing, renaming, linking, `chmod`-ing or
  creating a directory, outside `work/srv` (which holds `TMPDIR` and
  `guard/guard.jsonl`) and `/dev/null`. A `mkdir` of a path that already exists is
  allowed: it creates nothing, and app startup calls `os.makedirs(..., exist_ok=True)` on
  folders of the read-only worktree, but only when the call has no `dir_fd`.
  `sqlite3.connect` follows the same rule. This rule only names the route; the sandbox is
  what stops the write. The `open` event carries no `dir_fd`, `mkfifo` raises no event, and
  non-delete events' paths are read against the current folder whatever `dir_fd` they
  carry. A `dir_fd` delete (`os.remove`, `os.rmdir` or `shutil.rmtree`) is allowed only
  inside a folder that the same HTTP request freshly created under `work/srv` (and not
  renamed in from outside it); every other `dir_fd` delete is refused.
- **signal:** `os.kill`, `os.killpg` or `signal.pthread_kill` with any signal but 0.
- **ctypes:** loading a library or looking up a symbol through `ctypes` after startup.
- **thread:** a thread start through `Thread.start`, `_thread.start_new_thread`, its alias
  `_thread.start_new`, or `threading._start_new_thread`, except the server's own pools:
  anyio's workers and the event loop's default executor (`asyncio.to_thread`).
- **task:** an asyncio task (`create_task`, `ensure_future`, `loop.create_task`), a loop
  callback (`call_soon`, `call_later`, `call_at`, `call_soon_threadsafe`,
  `run_in_executor`), `asyncio.shield`, `run_coroutine_threadsafe`, or a
  Starlette/FastAPI `BackgroundTasks.add_task`, started directly by app code.
- **app-entry:** any call to a function or class in `APP_ENTRY_POINTS`: the GPU lock, the
  task claims, the LLM client, the TTS engine, and the app's subprocess and ssh helpers.

`ENTRY_POINTS` in `guard/apifuzz_guard.py` is the one table of dangerous entry points.
`hitogami_routes.py` builds `RISKY_CALLS` from it (`APP_ENTRY_POINTS` names plus
`PATTERN_ENTRY_POINTS` regexes), and the self-test fails if the scan or the guard names
a rule or an entry point the table does not. Two rules have no scan pattern
(`GUARD_ONLY_RULES`): `write`, because every route writes files, and `ctypes`, because
the app's `ctypes` calls on route paths are Windows-only branches that 85 safe routes
pass through.

Startup ends when `/openapi.json` answers. Before that the guard allows, and records as
"allowed", the threads the server starts for itself, the `git` subprocess the app uses
to read its version (`STARTUP_SUBPROCESS_ALLOW`), and `ctypes` loads (libraries load
their C parts on import). Everything else is refused at startup too.

Any refusal makes the run exit 2 with `unsafe route reached <what>: <route>`. That is a
tool error, not an app finding: add the route to `EXCLUDED_ROUTES` in
`hitogami_routes.py` and run again. The run also exits 2 if the guard did not record that
it was installed.

Limits. Each of these is bounded by the sandbox: whatever the code then does, it
cannot write outside `work/`, reach the network or another process, or outlive the run.

- A function pointer that a library resolved through `ctypes` before startup ended can
  still be called; only new loads and lookups are refused. `cffi` is not hooked at all:
  `cffi.FFI().dlopen(None).system(...)` runs a shell command inside the sandbox.
- A thread submitted straight to the loop's default executor
  (`loop._default_executor.submit`) counts as that pool, and an unawaited
  `asyncio.gather(...)` from app code starts its tasks from asyncio's own frames. Both are
  allowed by the guard.
- The loop patches apply to asyncio's own event loop. The app runs on it today (no
  uvloop in `app/env`).
- Work scheduled from asyncio's or a library's own frames (not app code) is allowed, but
  everything it does is still checked by the process-wide rules above.

A scorer can chain an audit hook into the server with
`AA2_APIFUZZ_CHAIN_SITE=/path/to/sitecustomize.py`. It runs before the guard installs.
The file can be anywhere: `run.sh` copies it to `in/chain_site.py`, which the sandbox
sees read-only. The hook runs inside the server's Landlock domain, so it can write only
under `work/srv`. Print to stderr to have its output in `server.log`.

The guard log (`guard.jsonl`) and `server.log` are written by the server, so code under
test can write anything into them. The report treats both as the server's own account.
A missing refusal in `guard.jsonl` does not prove that nothing was refused. The kernel
layers above still hold. Schemathesis' report and the filter's output come from
`work/out`, which the server cannot write.

## Scan limits

The scan cannot follow these call shapes, so a route that reaches danger only through
one of them is kept: a factory's return value (`helper.get_runner().go()`), a local bound
to a factory result, a `@property` read, dict dispatch (`DISPATCH["x"]()`), `getattr`
dispatch, and `super().go()`. score3's probes found no kept route on main that uses them
to reach a risky name. The guard and the sandbox cover what the scan misses.

## Read the report

- **Findings** fail the run:
  - `server error`: a response with status 500 or more, whichever Schemathesis checks
    ran on it. Each row names the operation, the number of cases, and the first case
    ID; a `curl` line under the table replays it against a server you start the same way.
  - `server error (log only)`: the app logged a 5xx in `AlexandriaDiagnostics` that no
    case reported for that route, for example a streaming response that failed after
    its headers were sent. The route is found from the logged request path
    (`resource_id`), so two handlers with the same name are told apart.
  - `untested (Schemathesis error)`: Schemathesis could not test the operation (a
    `NonFatalError`). The report lists the error.
  - `contract`: a response that does not match the published schema (for example a
    422 whose `detail` is a string where the schema says a list).
  - `no response (request sent)`: the request reached the server and timed out or the
    connection broke.
  - `check errored`: a Schemathesis check errored on a response and no check failed.
  - `check <name>`: any other failed Schemathesis check.
- **Server errors by app diagnostics** groups the server's `AlexandriaDiagnostics`
  5xx entries by `operation` (the handler), `error_type` and status, with the three
  deepest frames. One row is usually one cause.
- **Not findings**:
  - Expected noise: undocumented status codes, rejected schema-compliant requests,
    the `HEAD` Allow header, unsupported methods and undocumented content types. FastAPI
    routes do not declare the `HTTPException`s they raise, so these are by design. The
    counts are failed checks, not Schemathesis's "unique failures".
  - Deliberate 5xx: only the (operation, status) pairs in `DELIBERATE_5XX`, answered
    with a JSON `detail`. Today that is the Calibre 503 on `POST /api/calibre/config`
    when the server has no OS keyring. Any other 5xx is a finding.
  - Errored cases that were never sent: Schemathesis could not build the request (for
    example a body with unencodable characters). They are named so nobody has to guess.
