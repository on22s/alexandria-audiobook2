# Inspecting live slow or stuck jobs with py-spy

When logs and `/api/status/eta` don't show where a job spends its time, use `py-spy`. Install the version pinned in `app/requirements-debug.txt` outside `app/env`. It attaches without restarting the job or changing its code.

- By default, `py-spy` pauses the job briefly for each sample. The job resumes after each pause and can run to completion.
- If the job must run without pauses, add `--nonblocking` to `dump` or `record`. This can miss a sample or return a partial stack.

Find the target PID safely by reading the process list (never match a command line with `pgrep -f` or `pkill -f`):

```bash
pgrep -a python
```

Set `pid` to the numeric PID of the AA2 process you want to inspect.

- For each recording, run `umask 077 && mktemp -d` in a subshell. You get a new private directory with mode `0700` and keep your shell's umask.
- Avoid bare `mktemp -d`. With an outer umask of `0177`, the directory has mode `0600`. Without execute permission, you can't access the capture.
- The unique directory prevents overwrites and keeps stack traces private even if the SVG has mode `0644` in shared `/tmp`.

```bash
pid=12345

# Quick snapshot of every thread's current stack ("stuck or slow?")
py-spy dump --pid "$pid"

# Flame graph over 60 seconds without restarting the job (3 seconds works for a smoke check)
out_dir="$(umask 077 && mktemp -d)" &&
  py-spy record --pid "$pid" --duration 60 -o "$out_dir/profile.svg"
```

## Linux Yama ptrace_scope

On Linux, check `cat /proc/sys/kernel/yama/ptrace_scope` before attaching. Verified on Linux with `py-spy 0.4.4` and `ptrace_scope=1`: attaching with `py-spy dump --pid "$pid"` or `py-spy record --pid "$pid"` from another terminal, from a sibling command in the same shell, or against a detached `systemd-run --user` process fails with exit 1 (`Permission Denied`), because `ptrace_scope=1` restricts tracing to ancestor processes unless the target calls `prctl(PR_SET_PTRACER, ...)`.

For an existing Linux job outside the profiler's process tree with `ptrace_scope=1`, keep the host's Yama `ptrace` policy. Never lower `kernel.yama.ptrace_scope`. We did not run the elevated commands below during verification.

1. Use only authorized elevation via `sudo` or `CAP_SYS_PTRACE`. Use a trusted absolute path to an administrator-verified `py-spy` binary, such as `/usr/local/bin/py-spy`.
2. Never forward a user-writable `PATH` into `sudo`.
3. Create the private recording directory as the operator before running the profiler with `sudo`.

```bash
pid=12345
sudo /usr/local/bin/py-spy dump --pid "$pid"
out_dir="$(umask 077 && mktemp -d)" &&
  sudo /usr/local/bin/py-spy record --pid "$pid" --duration 60 -o "$out_dir/profile.svg"
```

## Unprivileged methods with ptrace_scope=1

Two unprivileged methods returned exit 0 on Linux with `ptrace_scope=1`.

**Method 1.** Launch the command as a child of `py-spy record`.

- When launching a child, use `--duration` only for a disposable smoke test or reproduction. When the timer expires, `py-spy` terminates that child.
- Omit `--duration` to let the child run to completion.
- For an existing job, attach with `--pid`. When the timer expires, `py-spy` detaches and leaves the job running.

For unit tests, run from the repository root with `PYTHONPATH=.:app` so root packages such as `alexandria_alignment` resolve (in a git worktree without a local `app/env`, set `PY` to the main checkout's `app/env/bin/python`):

```bash
PY=app/env/bin/python

# Disposable duration-limited smoke run (terminates the child if still running at 3 s)
out_dir="$(umask 077 && mktemp -d)" &&
  PYTHONPATH=.:app py-spy record --duration 3 -o "$out_dir/profile.svg" -- \
    "$PY" -m unittest tests.test_script_preflight

# Omit --duration to let a spawned command run to completion
out_dir="$(umask 077 && mktemp -d)" &&
  PYTHONPATH=.:app py-spy record -o "$out_dir/profile.svg" -- \
    "$PY" -m unittest tests.test_script_preflight
```

**Method 2.** In the subshell or script that launched a direct child, replace the parent shell process with `exec` so `py-spy` inherits the parent PID and captures the child's stack.

```bash
pid=12345  # or pid="$!" right after launching the direct child with &
exec py-spy dump --pid "$pid"
```
