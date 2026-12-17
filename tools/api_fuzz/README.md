# Schemathesis route check

On demand, not part of required CI. Run it on a PR that adds or changes an HTTP
route in `app/routers/`. It starts the app at one commit and fuzzes its safe
routes with [Schemathesis](https://schemathesis.readthedocs.io/) 4.30.1.

## Set up once

```bash
tools/api_fuzz/run.sh --setup      # uv venv in /var/tmp/aa2-apifuzz-venv, pinned by app/requirements-apifuzz.txt
tools/api_fuzz/run.sh --selftest   # offline: scan, filter, triage and runtime-guard checks
```

Never install Schemathesis into `app/env`. Set `AA2_APIFUZZ_VENV` to use another venv.

## Run

```bash
# Routes a PR changed. Falls back to the full check when the diff is not confined to route handlers.
tools/api_fuzz/run.sh --commit <pr-head> --changed-against <base> --out /var/tmp/aa2-apifuzz-out.pr

# Every safe route.
tools/api_fuzz/run.sh --commit origin/main --out /var/tmp/aa2-apifuzz-out.main
```

What `run.sh` does:

1. Adds a scratch detached worktree of the commit and an empty `ALEXANDRIA_DATA_DIR`, both
   under `/var/tmp/aa2-apifuzz-scratch.*`.
2. Scans the routes (`api_fuzz.py scan`). For each handler it follows every call into
   other app modules, transitively: same-module functions, `module.func()`, imported
   names, constructors (`Cls.__init__`) and functions passed to a call. A route is
   risky when anything it reaches mentions a `RISKY_CALLS` name (GPU lock, task claims,
   background tasks, threads, subprocess, TTS, LLM clients, network, Hugging Face).
   Comments and docstrings are ignored.
3. Runs `serve.sh`, inside `unshare -rn` when the machine allows it (no network at
   all, only loopback). It starts `app.py` on a free `127.0.0.1` port at `nice 19` with:
   - `HIP_VISIBLE_DEVICES`, `ROCR_VISIBLE_DEVICES` and `CUDA_VISIBLE_DEVICES` empty;
   - `HF_HUB_OFFLINE=1`, `TRANSFORMERS_OFFLINE=1`, and `HF_HOME`, `XDG_CACHE_HOME`,
     `TORCH_HOME` in the scratch folder;
   - the runtime guard (`guard/`) on `PYTHONPATH`. See "Runtime guard" below.
4. Filters `/openapi.json` (`api_fuzz.py filter`). An operation is left out when the
   scan found it risky, its path matches `PATH_WORDS`, it is listed in `EXCLUDED_ROUTES`,
   or the scan did not find it at all. `excluded_routes.txt` gives each reason.
5. With `--changed-against`, keeps only routes whose handler (decorators included) has a
   changed line. It runs the full check instead, and says why in the report's `mode`
   line, when the diff changes an app module that is not a router, changes a router
   outside its handlers (a shared helper or an import), deletes an app file, selects no
   route, or selects only routes the safety rule excludes.
6. Runs `st run` with `--seed 1217 --max-examples 25 --request-timeout 30 --workers 1
   --continue-on-failure`, stops the server by PID, then writes `report.md` and
   `summary.json`.

The server and the scratch worktree are removed on exit, Ctrl-C and `kill`. Only this
run's own worktree is removed; other worktree records are left alone.

Exit codes: 0 no findings, 1 findings, 2 the tool failed (read the console, `server.log`
and the report), 64 a usage error such as a missing option value.

## Runtime guard

The scan is a static guess and can miss a path. `guard/sitecustomize.py` loads
`guard/apifuzz_guard.py` into the scratch server only (never into app code). It refuses,
raising `UnsafeRouteRefused`, and records with the route frames and the stack in
`guard.jsonl`:

- a socket connect, `sendto` or name lookup to a host that is not loopback;
- any subprocess, `os.system`, `os.posix_spawn`, `os.exec*` or `os.fork` (`os.spawn*`);
- a thread start, except the server's own pools: anyio's workers and the event loop's
  default executor (`asyncio.to_thread`);
- an asyncio task (`create_task`, `ensure_future`, `loop.create_task`) or a
  Starlette/FastAPI `BackgroundTasks.add_task` started directly by app code;
- any call to `check_global_gpu_lock`, `claim_gpu_task`, `reserve_background_task`,
  `activate_background_task_claim`, `register_claimed_background_task`,
  `schedule_claimed_background_task`, `run_claimed_task_worker`,
  `start_claimed_task_thread`, `_make_llm_client`, `get_engine`, or `TTSEngine()`.

Startup ends when `/openapi.json` answers. Before that the guard allows, and records as
"allowed", the threads the server starts for itself and the `git` subprocess the app
uses to read its version (`STARTUP_SUBPROCESS_ALLOW`). Everything else is refused at
startup too.

Any refusal makes the run exit 2 with `unsafe route reached <what>: <route>`. That is a
tool error, not an app finding: add the route to `EXCLUDED_ROUTES` in `api_fuzz.py` and
run again. The run also exits 2 if the guard did not record that it was installed.

A scorer can chain an audit hook into the server with
`AA2_APIFUZZ_CHAIN_SITE=/path/to/sitecustomize.py`; it runs before the guard installs.

## Read the report

- **Findings** fail the run:
  - `server error`: a 5xx. Each row names the operation, the number of cases, and the
    first case ID; a `curl` line under the table replays it against a server you start
    the same way.
  - `server error (log only)`: the app logged a 5xx in `AlexandriaDiagnostics` that no
    failed check reported, for example a streaming response that failed after its
    headers were sent.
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
