# Schemathesis route check

On demand, not part of required CI. Run it on a PR that adds or changes an HTTP
route in `app/routers/`. It starts the app at one commit and fuzzes its safe
routes with [Schemathesis](https://schemathesis.readthedocs.io/) 4.30.1.

## Set up once

```bash
tools/api_fuzz/run.sh --setup      # uv venv in /var/tmp/aa2-apifuzz-venv, pinned by app/requirements-apifuzz.txt
tools/api_fuzz/run.sh --selftest   # offline: filter and triage checks, no server
```

Never install Schemathesis into `app/env`. Set `AA2_APIFUZZ_VENV` to use another venv.

## Run

```bash
# Routes a PR changed (measured 17-19 s): handler function changed between BASE and the commit.
tools/api_fuzz/run.sh --commit <pr-head> --changed-against <base> --out /var/tmp/aa2-apifuzz-out.pr

# Every safe route (measured 2026-12-17 on main: 102 s in total, 82 s of it Schemathesis).
tools/api_fuzz/run.sh --commit origin/main --out /var/tmp/aa2-apifuzz-out.main
```

What `run.sh` does:

1. Adds a scratch detached worktree of the commit and an empty `ALEXANDRIA_DATA_DIR`, both
   under `/var/tmp/aa2-apifuzz-scratch.*`.
2. Starts `app.py` from that worktree on a free `127.0.0.1` port, at `nice 19`, with
   `HIP_VISIBLE_DEVICES`, `ROCR_VISIBLE_DEVICES` and `CUDA_VISIBLE_DEVICES` empty.
3. Fetches `/openapi.json` and filters it (`api_fuzz.py filter`). A route is left out when
   its handler, or a same-module function it calls, mentions the GPU lock, background
   tasks, threads, subprocess, TTS, an LLM client, httpx/requests or ssh, or when its path
   matches the path-word list. Both lists are in `api_fuzz.py` (`RISKY_CALLS`,
   `PATH_WORDS`). The excluded and kept counts are printed; the excluded routes are in
   `excluded_routes.txt`.
4. With `--changed-against`, keeps only routes whose handler function (decorators
   included) has a changed line. It prints each changed route and whether it was fuzzed
   or excluded by the safety rule. A change in a helper outside the handler does not
   select the route; run the full check for that.
5. Runs `st run` with `--seed 1217 --max-examples 25 --request-timeout 30 --workers 1
   --continue-on-failure`.
6. Stops the server by PID, then writes `report.md` and `summary.json`.

The server and the scratch worktree are removed on exit, Ctrl-C and `kill`.
Exit codes: 0 no findings, 1 findings, 2 the tool failed (see the console and `server.log`).

## Read the report

- **Findings** fail the run:
  - `server error`: a 500. Each row names the operation, the number of cases, and the
    first case ID; a `curl` line under the table replays it against a server you start
    the same way.
  - `contract`: a response that does not match the published schema (for example a
    422 whose `detail` is a string where the schema says a list).
  - `errored (sent, no response)`: the request reached the server and timed out or
    the connection broke.
  - `check <name>`: any other failed Schemathesis check.
- **Server errors by app diagnostics** groups the server's `AlexandriaDiagnostics`
  500 entries by `operation` (the handler) and `error_type`, with the three deepest
  frames. One row is usually one cause.
- **Not findings**:
  - Expected noise: undocumented status codes, rejected schema-compliant requests,
    the `HEAD` Allow header, unsupported methods and undocumented content types. FastAPI
    routes do not declare the `HTTPException`s they raise, so these are by design. The
    counts are failed checks, not Schemathesis's "unique failures".
  - Deliberate 5xx: a non-500 5xx with a JSON `detail`, such as the Calibre 503 when the
    OS keyring is unavailable.
  - Errored cases that were never sent: Schemathesis could not build the request (for
    example a body with unencodable characters). They are named so nobody has to guess.
