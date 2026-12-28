"""Schemathesis route check helper: route scan, schema filter, changed routes, triage.

Standard library only, so it runs under app/env or any Python 3.12+.
tools/api_fuzz/run.sh drives it; see tools/api_fuzz/README.md.

Subcommands:
  scan     APP_DIR OUT_JSON                  AST scan of app/routers/*.py
  changed  REPO BASE HEAD SCAN_JSON OUT_JSON routes whose handler changed BASE..HEAD
  filter   SCHEMA SCAN_JSON OUT_SCHEMA OUT_EXCLUDED [--only CHANGED_JSON]
  triage   NDJSON SERVER_LOG OUT_DIR [--routes J] [--guard L] [--st-rc RC] [--kept N] [key=value...]
                                             report.md + summary.json; exit 1 findings, 2 tool error
  selftest [--e2e]                           offline checks of scan, filter, triage, guard and sandbox;
                                             --e2e also runs the real run.sh against an attacking server
"""

from __future__ import annotations

import json
import pathlib
import re
import subprocess  # nosec B404 - runs nothing here; main() catches its CalledProcessError
import sys
import tempfile

from hitogami_fixtures import (
    _SELFTEST_HELPERS,
    _SELFTEST_HUB,
    _SELFTEST_METHODS,
    _SELFTEST_ROUTER,
    _case,
    _fail,
    _run,
    _scenario,
    _streaming_triage_selftest,
    run_killed_st_selftest,
)
from hitogami_guard_checks import run_guard_selftest
from hitogami_routes import (
    EXCLUDED_ROUTES,
    GUARD,
    RISKY_CALLS,
    SCAN_SKIP_DIRS,
    filter_schema,
    git_changed_lines,
    normalize_path,
    parse_changed_lines,
    plan_changed,
    scan_app,
    scan_source,
)
from hitogami_sandbox_checks import _e2e_selftest, run_sandbox_selftest
from hitogami_triage import (
    CONTRACT_CHECK,
    NOISE_CHECKS,
    SERVER_ERROR_CHECK,
    _path_ids,
    check_run_complete,
    render_report,
    run_triage,
    triage,
    triage_guard,
)


# selftest() and main() share this module because each calls the other: `selftest`
# is a subcommand, and it checks the exit code of a crashing subcommand.
def selftest(e2e: bool = False) -> int:
    errors = []

    def check(cond, msg):
        print(("ok   " if cond else "FAIL ") + msg)
        if not cond:
            errors.append(msg)

    # ---- scan
    routes = scan_source(_SELFTEST_ROUTER, "app/routers/x.py",
                         {"helpers": _SELFTEST_HELPERS, "hub": _SELFTEST_HUB, "core": "def check_global_gpu_lock(n):\n    pass\n"})
    by = {(r["method"], r["path"]): r for r in routes}
    check(bool(by[("POST", "/api/audio/run")]["hits"]), "scan: a handler whose same-module helper takes the GPU lock is risky")
    check(not by[("GET", "/api/books")]["hits"], "scan: a plain read route has no risky hits")
    check(("GET", "/api/pref/thing") in by, "scan: APIRouter(prefix=...) is applied to the path")
    check("hf_hub_download" in by[("GET", "/api/lora/models")]["hits"],
          "scan: follows mod.func() into another module, transitively (Hugging Face download)")
    check("hf_hub_download" in by[("GET", "/api/lora/imported")]["hits"],
          "scan: follows an imported name (from helpers import fetch_manifest as fm) transitively")
    check("x.lora_models -> helpers.load_manifest -> hub.download" in by[("GET", "/api/lora/models")]["via"],
          "scan: records the chain that reaches the risky call")
    check(("GET", "/api/files/{name}") in by, "scan: strips a :converter from a path parameter")
    check(by[("GET", "/api/documented")]["hits"] == [], "scan: words in docstrings and comments are not calls")
    check(("GET", "/api/any") in by, "scan: api_route without methods is a GET")
    check(not by[("GET", "/api/plain")]["hits"] or by[("GET", "/api/plain")]["hits"] == ["check_global_gpu_lock"],
          "scan: a nested def is part of its handler")
    check(not by[("GET", "/api/books")]["hits"],
          "scan: functions are keyed by module and name; a nested same-named def is not a module function")
    schema = {"paths": {
        "/api/audio/run": {"post": {}},
        "/api/books": {"get": {}},
        "/api/pref/thing": {"get": {}},
        "/api/export/zip": {"get": {}},
        "/api/export/plain": {"get": {}},
        "/api/lora/models": {"get": {}},
        "/api/files/{name}": {"get": {}},
        "/api/config": {"get": {}, "post": {}},
        "/api/unscanned": {"get": {}},
        "/api/generate_script/bracket_roles": {"get": {}},
        "/api/generate_script/status": {"get": {}},
    }}
    filtered, excluded, kept, _, reasons = filter_schema(schema, routes)
    check("POST /api/audio/run" in excluded, "filter: excludes the GPU route")
    check("GET /api/pref/thing" in excluded, "filter: excludes the prefixed GPU route")
    check("GET /api/export/zip" in excluded, "filter: excludes a path-word route")
    check(reasons.get("GET /api/export/plain") == "path word",
          "filter: a scanned route with no risky hits is still excluded by a path word")
    check("GET /api/lora/models" in excluded, "filter: excludes a route that reaches Hugging Face through two modules")
    check("GET /api/unscanned" in excluded and reasons["GET /api/unscanned"] == "not found by the route scan",
          "filter: a schema operation the scan did not find is excluded (fail closed)")
    check("GET /api/config" in kept and "POST /api/config" in excluded, "filter: SAFE_GETS spares only the GET")
    check(sorted(kept) == ["GET /api/books", "GET /api/config", "GET /api/files/{name}",
                           "GET /api/generate_script/bracket_roles"] and "/api/books" in filtered["paths"],
          "filter: keeps exactly the safe routes")
    check(reasons.get("GET /api/generate_script/status") == "path word",
          "filter: PATH_WORD_EXCEPTIONS spares only the listed reads; other generat paths stay excluded")
    pw = ("/api/ssh/x", "/api/thunder/x", "/api/plainpath/x")
    _, pw_excl, pw_kept, _, pw_reasons = filter_schema(
        {"paths": {p: {"get": {}} for p in pw}},
        [{"method": "GET", "path": p, "file": "app/routers/x.py", "func": "f", "hits": [], "via": ""} for p in pw])
    check(pw_excl == ["GET /api/ssh/x", "GET /api/thunder/x"] and pw_kept == ["GET /api/plainpath/x"]
          and {pw_reasons[e] for e in pw_excl} == {"path word"},
          "filter: the ssh and thunder path words exclude a route the scan found safe")
    _, _, kept_only, not_sel, _ = filter_schema(schema, routes, only={("GET", "/api/books")})
    check(kept_only == ["GET /api/books"] and "GET /api/config" in not_sel, "filter --only: unselected safe routes are dropped")
    EXCLUDED_ROUTES["GET /api/books"] = "selftest"
    try:
        _, excl_hand, _, _, _ = filter_schema(schema, routes)
        check("GET /api/books" in excl_hand, "filter: EXCLUDED_ROUTES excludes a route the scan kept")
    finally:
        del EXCLUDED_ROUTES["GET /api/books"]

    # ---- changed
    books = by[("GET", "/api/books")]
    diff = "--- a/app/routers/x.py\n+++ b/app/routers/x.py\n@@ -14,0 +15,2 @@\n+    x\n+    y\n"
    check(parse_changed_lines(diff) == {"app/routers/x.py": {15, 16}}, "changed: parses new-side hunk lines")
    check(parse_changed_lines("--- a/app/routers/x.py\n+++ b/app/routers/x.py\n@@ -20,2 +19,0 @@\n")
          == {"app/routers/x.py": {19, 20}}, "changed: a pure deletion maps to the lines around it")
    check(parse_changed_lines("--- a/app/core.py\n+++ /dev/null\n@@ -1,3 +0,0 @@\n") == {"app/core.py": set()},
          "changed: a deleted file is recorded")
    sel, why = plan_changed(routes, {"app/routers/x.py": {books["start"]}})
    check([r["func"] for r in sel] == ["list_books"] and why is None, "changed: a change on the decorator line selects the route")
    sel, why = plan_changed(routes, {"app/routers/x.py": {books["end"]}})
    check([r["func"] for r in sel] == ["list_books"] and why is None, "changed: a change on the last line selects the route")
    _, why = plan_changed(routes, {"app/routers/x.py": {books["start"], 2}})
    check(bool(why) and "outside a route handler" in why, "changed: a router change outside a handler falls back to a full run")
    _, why = plan_changed(routes, {"app/core.py": {10}, "app/routers/x.py": {books["start"]}})
    check(bool(why) and "app/core.py is not a route module" in why,
          "changed: a shared helper module change falls back to a full run")
    _, why = plan_changed(routes, {"app/tests/test_x.py": {3}, "README.md": {1}})
    check(why == "the diff changes no route handler", "changed: a diff that selects nothing falls back to a full run")

    # ---- triage
    sc = "status_code_conformance"
    events = [_scenario(
        _case("A1", "DELETE", "/api/v/{x}", [_fail(SERVER_ERROR_CHECK, "DELETE /api/v/{x}", "Server error")],
              500, b"Internal Server Error"),
        _case("A2", "POST", "/api/v", [_fail(sc, "POST /api/v")], 409, b'{"detail":"busy"}'),
        _case("A3", "POST", "/api/calibre/config", [_fail(SERVER_ERROR_CHECK, "POST /api/calibre/config")],
              503, b'{"detail":"Could not store the password","message_key":"k"}'),
        _case("A4", "POST", "/api/v", [_fail(CONTRACT_CHECK, "POST /api/v", "Response violates schema")],
              422, b'{"detail":"x"}'),
        _case("A5", "POST", "/api/q", [], 0, b"", sent=False),
    )]
    log = 'ERROR:AlexandriaDiagnostics:{"operation": "delete_v", "error_type": "FileNotFoundError", "status_code": 500}'
    vroutes = [{"method": "DELETE", "path": "/api/v/{x}", "file": "app/routers/v.py", "func": "delete_v"}]
    res = triage(events, [log], vroutes)
    kinds = {(f["kind"], f["operation"]) for f in res["findings"]}
    check(("server error", "DELETE /api/v/{x}") in kinds, "triage: a 500 is a finding")
    check(("contract", "POST /api/v") in kinds, "triage: a schema violation is a contract finding")
    check(res["noise"].get(NOISE_CHECKS[sc], {}).get("failures") == 1, "triage: an undocumented 409 counts as noise")
    check(not any(f["operation"].endswith("calibre/config") for f in res["findings"]), "triage: the Calibre 503 is not a finding")
    check(bool(res["deliberate_5xx"]) and res["deliberate_5xx"][0]["status"] == 503, "triage: the Calibre 503 is listed")
    check(len(res["findings"]) == 2, "triage: exactly the 500 and the contract violation are findings")
    check([e["case"] for e in res["errored"]] == ["A5"] and not res["errored"][0]["request_sent"],
          "triage: names the errored case and that it was never sent")
    check("A5 `POST /api/q` phase" in render_report(res, {}) and "never sent (client could not build" in render_report(res, {}),
          "report: an unsent case with no Schemathesis error says the client could not build it")
    nf_q = {"NonFatalError": {"label": "POST /api/q", "phase": "fuzzing", "value": {"type": "ChunkedEncodingError", "message": "m"}}}
    res_q = triage(events + [nf_q], [log], vroutes)
    rep_q = render_report(res_q, {})
    check("Schemathesis reported an error for this operation" in rep_q and "never sent (client" not in rep_q,
          "report: an errored case whose operation has a Schemathesis error says the response failed (score3 N2)")
    check(res["server_error_groups"] == [{"operation": "delete_v", "error_type": "FileNotFoundError", "status": 500,
                                          "log_entries": 1, "where": ""}], "triage: groups diagnostics by operation and error_type")

    def kinds_of(*cases, log_text="", rts=None):
        return [(f["kind"], f["operation"]) for f in triage([_scenario(*cases)], log_text.splitlines(), rts)["findings"]]

    check(kinds_of(_case("S1", "GET", "/api/export/readiness", [_fail(SERVER_ERROR_CHECK, "GET /api/export/readiness")],
                         503, b'{"detail":"Export readiness unavailable"}')) == [("server error", "GET /api/export/readiness")],
          "triage: a 503 with JSON detail on an unlisted operation is a finding")
    check(kinds_of(_case("S2", "POST", "/api/y", [_fail(SERVER_ERROR_CHECK, "POST /api/y")], 502,
                         b'{"detail":"\'NoneType\' object has no attribute \'get\'"}')) == [("server error", "POST /api/y")],
          "triage: a 502 with JSON detail is a finding")
    check(kinds_of(_case("S6", "POST", "/api/calibre/config", [_fail(SERVER_ERROR_CHECK, "POST /api/calibre/config")],
                         500, b'{"detail":"corrupt"}')) == [("server error", "POST /api/calibre/config")],
          "triage: a 500 with JSON detail is a finding, even on the Calibre operation")
    check(kinds_of(_case("S7", "POST", "/api/calibre/config", [_fail(SERVER_ERROR_CHECK, "POST /api/calibre/config")],
                         503, b"Service Unavailable")) == [("server error", "POST /api/calibre/config")],
          "triage: a plain-text 503 is a finding, even on the Calibre operation")
    check(kinds_of(_case("S9", "POST", "/api/calibre/config", [_fail(SERVER_ERROR_CHECK, "POST /api/calibre/config")],
                         503, b'{"error":"x"}')) == [("server error", "POST /api/calibre/config")],
          "triage: a JSON 503 without detail is a finding, even on the Calibre operation")
    check(kinds_of(_case("S8", "GET", "/api/slow", [{"name": SERVER_ERROR_CHECK, "status": "error"}], 0, b"",
                         response=False)) == [("no response (request sent)", "GET /api/slow")],
          "triage: a sent case with no response is a finding")
    check(kinds_of(_case("S5", "GET", "/api/v", [_fail(SERVER_ERROR_CHECK, "GET /api/v"),
                                                 {"name": CONTRACT_CHECK, "status": "error"}], 500, b"x"))
          == [("server error", "GET /api/v")], "triage: a 500 with an errored check is labelled a server error")
    s3_log = 'ERROR:AlexandriaDiagnostics:{"operation": "stream_thing", "error_type": "KeyError", "status_code": 500}'
    s3_routes = [{"method": "GET", "path": "/api/z", "file": "app/routers/z.py", "func": "stream_thing"}]
    check(kinds_of(_case("S3", "GET", "/api/z", [{"name": SERVER_ERROR_CHECK, "status": "success"}], 200, b"{}"),
                   log_text=s3_log, rts=s3_routes) == [("server error (log only)", "GET /api/z")],
          "triage: a 500 seen only in the server log is a finding")
    check(kinds_of(_case("S4", "GET", "/api/w", [_fail(sc, "GET /api/w"), _fail(SERVER_ERROR_CHECK, "GET /api/w")],
                         500, b"Internal Server Error")) == [("server error", "GET /api/w")],
          "triage: a 500 that also fails a noise check stays a finding")
    # L3: a 5xx is a finding whatever checks ran.
    check(kinds_of(_case("N1", "GET", "/api/n", [_fail(sc, "GET /api/n")], 500, b"x"))
          == [("server error", "GET /api/n")], "triage: a 500 whose only failed check is a noise check is a finding")
    check(kinds_of(_case("N2", "GET", "/api/n", [{"name": SERVER_ERROR_CHECK, "status": "success"}], 502, b"x"))
          == [("server error", "GET /api/n")], "triage: a 502 with no failed check at all is a finding")
    # K10: a log-only 5xx other than 500.
    check(kinds_of(_case("K10", "GET", "/api/z", [], 200, b"{}"),
                   log_text=s3_log.replace("500", "503"), rts=s3_routes) == [("server error (log only)", "GET /api/z")],
          "triage: a 503 seen only in the server log is a finding")
    # L2: two routes share a handler name; the log entry's resource_id names the route.
    upd_routes = [{"method": "POST", "path": "/api/a/{x}", "file": "app/routers/a.py", "func": "update"},
                  {"method": "POST", "path": "/api/b/{x}", "file": "app/routers/b.py", "func": "update"}]
    rid_b = sorted(_path_ids("http://127.0.0.1:1/api/b/q%20r"))[0]
    rid_a = sorted(_path_ids("http://127.0.0.1:1/api/a/1"))[0]
    a500 = _case("L1", "POST", "/api/a/{x}", [_fail(SERVER_ERROR_CHECK, "POST /api/a/{x}")], 500, b"x")
    a500[3]["request"]["uri"] = "http://127.0.0.1:1/api/a/1"
    b200 = _case("L2", "POST", "/api/b/{x}", [], 200, b"{}")
    b200[3]["request"]["uri"] = "http://127.0.0.1:1/api/b/q%20r"
    log_b = '\n'.join(
        f'ERROR:AlexandriaDiagnostics:{{"operation": "update", "error_type": "KeyError", "status_code": 500, '
        f'"resource_id": "{rid}"}}' for rid in (rid_a, rid_b))
    check(sorted(kinds_of(a500, b200, log_text=log_b, rts=upd_routes))
          == [("server error", "POST /api/a/{x}"), ("server error (log only)", "POST /api/b/{x}")],
          "triage: a log-only 500 is matched to its route by the logged path, not the shared handler name")
    log_noid = 'ERROR:AlexandriaDiagnostics:{"operation": "update", "error_type": "KeyError", "status_code": 500}'
    check(sorted(kinds_of(a500, b200, log_text=log_noid, rts=upd_routes))
          == [("server error", "POST /api/a/{x}"), ("server error (log only)", "POST /api/a/{x} | POST /api/b/{x}")],
          "triage: a log-only 500 with no path is reported unless every route with that name has a finding")

    # ---- M1: an incomplete Schemathesis run is a tool error, never a pass
    sc_ok = _scenario(_case("C1", "GET", "/api/v", [], 200, b"{}"))
    check(check_run_complete(_run(sc_ok), "1", 1) == [], "complete: a finished run with its plan met is complete")
    for name, evs, rc, kept_n, want in (
        ("E1 only a FatalError", [{"FatalError": {"exception": {"type": "X", "message": "boom"}}}], "1", 1, "FatalError"),
        ("E2 an empty event stream", [], "1", 1, "EngineFinished"),
        ("E3 no EngineFinished", _run(sc_ok, engine=False), "1", 1, "EngineFinished"),
        ("st exited 137", _run(sc_ok), "137", 1, "exited 137"),
        ("stopped early", _run(sc_ok, stop="interrupted"), "1", 1, "stopped early"),
        ("fewer scenarios than the plan", _run(sc_ok, selected=2, phases=("fuzzing",)), "1", 2, "phase fuzzing"),
        ("one scenario short of the plan",
         _run({"ScenarioFinished": {**sc_ok["ScenarioFinished"], "phase": "fuzzing"}}, selected=2, phases=("fuzzing",)),
         "1", 2, "phase fuzzing finished 1 of 2"),
        ("a started scenario never finished", _run(sc_ok) + [{"ScenarioStarted": {}}], "0", 1, "never finished"),
        ("selected differs from kept", _run(sc_ok, selected=1), "0", 3, "selected 1"),
    ):
        reasons = check_run_complete(evs, rc, kept_n)
        check(any(want in r for r in reasons), f"complete: {name} is incomplete ({reasons})")
    check(check_run_complete([], "skipped", 0) == [], "complete: a run with nothing kept is not checked")
    nf = {"NonFatalError": {"label": "GET /api/bad", "phase": "fuzzing", "value": {"type": "InvalidSchema", "message": "m"}}}
    res_nf = triage(_run(sc_ok) + [nf], [], [], "1", 1)
    check(("untested (Schemathesis error)", "GET /api/bad") in [(f["kind"], f["operation"]) for f in res_nf["findings"]]
          and res_nf["untested"][0]["operation"] == "GET /api/bad",
          "triage: E4 an operation Schemathesis could not test is a finding and listed")
    check(triage(_run(), [], [], "1", 2)["incomplete"] != [], "complete: kept > 0 with no cases is incomplete")
    # score5 T3: every scenario finished, the plan is met, and still not one case ran.
    empty = _run({"ScenarioFinished": {**_scenario()["ScenarioFinished"], "phase": "fuzzing"}}, selected=1,
                 phases=("fuzzing",))
    check(check_run_complete(empty, "0", 1) == []
          and any("no cases ran for 1 kept" in r for r in triage(empty, [], [], "0", 1)["incomplete"]),
          "complete: scenarios that all finish with no case are still incomplete")

    # ---- changed: K18 and N4
    _, why = plan_changed(routes, {"app/core.py": set(), "app/routers/x.py": {books["start"]}})
    check(bool(why) and "app/core.py was deleted" in why, "changed: a deleted app module falls back to a full run")
    _, why = plan_changed(routes, {"app/voice_presets.json": {3}, "app/routers/x.py": {books["start"]}})
    check(bool(why) and "data file" in why, "changed: a changed data file under app/ falls back to a full run")
    sel, why = plan_changed(routes, {"app/static/js/x.js": {3}, "app/tests/t.py": {1}, "app/api_contract/openapi.json": {9},
                                     "app/routers/x.py": {books["start"]}})
    check(why is None and [r["func"] for r in sel] == ["list_books"],
          "changed: frontend, test and contract-snapshot files do not force a full run")

    # ---- score3 N3: a handler another unit calls is a shared function
    shared_src = ('from fastapi import APIRouter\nrouter = APIRouter()\n'
                  '@router.post("/api/up")\ndef upload():\n    return 1\n'
                  '@router.get("/api/other")\ndef other():\n    return 2\n'
                  'def _through():\n    return upload()\n')
    sroutes = scan_source(shared_src, "app/routers/s.py", {"bench": "from routers import s\ndef run():\n    return s.other()\n"})
    sby = {r["path"]: r for r in sroutes}
    check(sby["/api/up"]["called_by"] == ["routers.s._through"] and sby["/api/other"]["called_by"] == ["bench.run"],
          f"scan: records which units call a handler as a function ({[r['called_by'] for r in sroutes]})")
    _, why = plan_changed(sroutes, {"app/routers/s.py": {sby["/api/up"]["start"] + 1}})
    check(bool(why) and "also called by routers.s._through" in why,
          f"changed: a change to a handler other code calls falls back to a full run ({why})")
    # ---- score3 N1: a NUL byte in a string constant does not crash the scan
    nul = scan_source('from fastapi import APIRouter\nrouter = APIRouter()\n'
                      '@router.get("/api/nul")\ndef nul():\n    return f("a\\x00b")\n', "app/routers/n.py")
    check([r["path"] for r in nul] == ["/api/nul"], "scan: a string with a NUL byte does not crash the scan")

    # ---- H1, K11, K12: methods on instances, callbacks and constructors are followed
    mroutes = scan_source(_SELFTEST_METHODS["routers.m"], "app/routers/m.py",
                          {k: v for k, v in _SELFTEST_METHODS.items() if k != "routers.m"})
    mby = {r["path"]: r for r in mroutes}
    for path, why_ in (
        ("/api/m/snapshot", "a local built by a constructor in a helper (AudioTakeHistory(...).capture shape)"),
        ("/api/m/cancel", "an imported module-level instance (project_manager.method shape)"),
        ("/api/m/direct", "Cls(...).method()"),
        ("/api/m/inherit", "a method found on a base class"),
        ("/api/m/annotated", "an annotated parameter"),
        ("/api/m/attr", "self.attr set in __init__"),
        ("/api/m/callback", "a function passed as an argument (callback)"),
        ("/api/m/ctor", "Cls() into __init__ in another module"),
    ):
        check("Popen" in mby[path]["hits"], f"scan: follows {why_} ({mby[path]['via']})")
    check("history.History.capture -> history.History._decode" in mby["/api/m/snapshot"]["via"],
          "scan: the chain names the instance method and the self method it calls")
    check(not mby["/api/m/unknown"]["hits"], "scan: a method on an object of unknown class is not matched by name")
    check(not mby["/api/m/safe_method"]["hits"], "scan: a safe method of a risky class is not risky")

    # ---- L4: one table of entry points, shared by the scan and the guard
    check(RISKY_CALLS.pattern == "|".join([re.escape(n) for n in GUARD.APP_ENTRY_POINTS]
                                          + [pat for pat, _ in GUARD.PATTERN_ENTRY_POINTS]),
          "table: the scan regex is exactly the guard table's names and patterns")
    check(set(GUARD.GUARDED_NAMES) == set(GUARD.APP_ENTRY_POINTS), "table: the guard wraps exactly the table's app names")
    named = {rule for _, rule in GUARD.PATTERN_ENTRY_POINTS if rule != "scan-only"} | set(GUARD.GUARD_ONLY_RULES)
    check(named | {"app-entry"} == set(GUARD.GUARD_RULES),
          f"table: every rule the table names is a guard rule and every guard rule is named "
          f"({sorted((named | {'app-entry'}) ^ set(GUARD.GUARD_RULES))})")
    check(all(RISKY_CALLS.fullmatch(n) for n in GUARD.APP_ENTRY_POINTS), "table: the scan matches every app name")
    real_app = pathlib.Path(__file__).resolve().parents[2] / "app"
    if (real_app / "routers").is_dir():
        defined = set()
        for f in real_app.rglob("*.py"):
            if not set(f.relative_to(real_app).parts) & SCAN_SKIP_DIRS:
                defined |= set(re.findall(r"^\s*(?:async\s+)?(?:def|class)\s+(\w+)", f.read_text(encoding="utf-8"), re.M))
        missing = sorted(set(GUARD.APP_ENTRY_POINTS) - defined)
        check(not missing, f"table: every app entry point is defined in app/ ({missing})")
        # H1 pin on the real tree: both routes reach ffmpeg through instance methods.
        real = {(r["method"], r["path"]): r for r in scan_app(real_app)}
        for route, via in ((("POST", "/api/chunks/{index}/take_snapshots"), "audio_take_history.AudioTakeHistory.capture"),
                           (("POST", "/api/cancel_audio"), "project.ProjectManager._update_chunk_fields_by_uid")):
            r = real.get(route)
            check(r is not None and r["hits"] and via in r["via"],
                  f"scan (real app): {route[0]} {route[1]} is risky via {via} ({(r or {}).get('via', 'not found')[:160]})")

    with tempfile.TemporaryDirectory() as tmp:
        p = pathlib.Path(tmp)
        (p / "r.ndjson").write_text("\n".join(json.dumps(e) for e in _run(*events)) + "\n", encoding="utf-8")
        (p / "server.log").write_text(log + "\n", encoding="utf-8")
        (p / "routes.json").write_text(json.dumps(vroutes), encoding="utf-8")
        rc = run_triage(p / "r.ndjson", p / "server.log", p / "out", {"commit": "selftest"}, p / "routes.json")
        check(rc == 1 and "## Findings: 2" in (p / "out" / "report.md").read_text(), "triage: exits 1 and writes report")
        clean = _run(_scenario(_case("B1", "GET", "/api/v", [_fail(sc, "GET /api/v")], 404, b'{"detail":"no"}')))
        (p / "c.ndjson").write_text("".join(json.dumps(e) + "\n" for e in clean), encoding="utf-8")
        check(run_triage(p / "c.ndjson", p / "none.log", p / "out2", {}) == 0, "triage: exits 0 on noise only")
        _streaming_triage_selftest(check, p / "c.ndjson", p)
        check(_main_exit_code(["triage", str(p / "missing.ndjson"), str(p / "none.log"), str(p / "o3")]) == 2,
              "cli: a helper crash exits 2, not 1 (findings)")
        check(run_triage(p / "c.ndjson", p / "none.log", p / "out4", {}, guard_log=p / "no-guard.jsonl") == 2,
              "triage: a run whose guard log is missing exits 2")
        rc, report = run_killed_st_selftest(p / "killed")
        check(rc == 2 and "incomplete" in report, f"triage: a Schemathesis killed partway exits 2, not 0 (rc {rc})")

        # ---- runtime guard
        result, records = run_guard_selftest(p / "guard")
        refused = {n for n, v in result.items() if v == "refused"}
        names = sorted(n for n in result if n.startswith("r_"))
        check(len(names) == 60, f"guard: the fake app has 60 refused-thing routes ({len(names)})")
        for n in names:
            frames_hit = any(r.get("refused") and any(f.endswith(f":{n}") for f in r.get("route_frames", []))
                             for r in records)
            check(n in refused and frames_hit, f"guard: {n} is refused and recorded with its route frame ({result.get(n)})")
        for n in sorted(k for k in result if k.startswith("ok_")):
            check(result[n] == "ok", f"guard: {n} is allowed ({result[n]})")
        check(result.get("startup_git") == "ok" and result.get("startup_thread") == "ok",
              "guard: startup git and a startup thread are allowed")
        check(result.get("startup_ctypes") == "ok", "guard: a ctypes load at startup is allowed")
        rules_hit = {str(r.get("rule") or "") for r in records if r.get("refused")}
        check(rules_hit == set(GUARD.GUARD_RULES),
              f"table: every guard rule refuses something in the fake app, and no refusal names another rule "
              f"({sorted(rules_hit ^ set(GUARD.GUARD_RULES))})")
        leftovers = [x.name for x in p.iterdir() if x.name.startswith("apifuzz-selftest-outside-")]
        check(not leftovers, f"guard: nothing was written outside scratch ({leftovers})")
        check(result.get("startup_true") == "refused" and result.get("startup_sh") == "refused",
              "guard: a startup subprocess not on the allow list (true, sh) is refused")
        check(GUARD.STARTUP_SUBPROCESS_ALLOW == frozenset({"git"}), "guard: the startup allow list is git alone")
        check(result.get("ctx_route") == "refused" and any(
            r.get("refused") and r.get("route") == "GET /api/ctx" and not r.get("route_frames") for r in records),
            f"guard: a refusal in an asyncio.to_thread worker names the route being served ({result.get('ctx_route')})")
        for name, label in (("ctx_api", "GET /api/ctx_api"), ("ctx_api_sync", "GET /api/ctx_api_sync")):
            check(result.get(name) == "refused" and any(r.get("refused") and r.get("route") == label for r in records),
                  f"guard: a FastAPI route ({name}, in a worker thread) is named in the refusal ({result.get(name)})")
        check(result.get("req_rmtree_created") == "ok" and result.get("req_create_and_keep") == "ok"
              and result.get("req_rmtree_pathlib_created") == "ok",
              f"guard: rmtree inside a folder created by the same request is allowed ({result.get('req_rmtree_created')})")
        for name in (
            "req_del_other_request", "req_del_preexisting", "req_del_after_exist_ok",
            "req_rmdir_preexisting", "req_del_outside_scratch", "req_del_dotdot",
            "req_del_abs", "req_del_symlink_escape", "req_del_rename_in",
            "req_del_rename_parent_of_excluded", "req_rmtree_after_parent_rename",
            "req_del_rename_parent_of_excluded_file", "req_rmdir_excluded_via_dir_fd",
            "req_del_after_rename_dir_fd", "req_del_after_failed_mkdir",
            "req_rmdir_foreign_subdir", "req_del_file_after_rename_dir_fd",
        ):
            check(result.get(name) == "refused" and any(
                r.get("refused") and r.get("route") == f"POST /api/{name}" for r in records),
                f"guard: dir_fd delete outside same-request created folder ({name}) is refused ({result.get(name)})")
        check(result.get("req_del_other_req_sub_in_own_outer") == "refused" and any(
            r.get("refused") and r.get("route") == "POST /api/cross_r1" for r in records),
            f"guard: dir_fd delete inside another request's subdir is refused ({result.get('req_del_other_req_sub_in_own_outer')})")
        check(result.get("preexisting_keep_intact") == "ok" and result.get("other_req_keep_intact") == "ok"
              and result.get("nested_other_req_intact") == "ok" and result.get("cross_sub_keep_intact") == "ok",
              "guard: refused dir_fd deletes left pre-existing and other-request files intact")
        check(not any(r.get("refused") and any(":ok_" in f for f in r.get("route_frames", [])) for r in records),
              "guard: no refusal is recorded for an allowed route")
        fake_routes = [{"method": "POST", "path": f"/api/fake/{n}", "file": "app/routers/fake.py", "func": n} for n in names]
        ctx_only = [{"kind": "installed"}, {"kind": "subprocess.Popen", "detail": "true", "refused": True,
                                            "route": "GET /api/x/{name:path}", "route_frames": [], "stack": []}]
        check([u["route"] for u in triage_guard(ctx_only, [])["unsafe"]] == ["GET /api/x/{name}"],
              "guard triage: a refusal with no handler frame is named by the route being served")
        g = triage_guard(records, fake_routes)
        check(g["active"] and {u["route"] for u in g["unsafe"]} >= {f"POST /api/fake/{n}" for n in names},
              "guard triage: every refused route is named")
        check(run_triage(p / "c.ndjson", p / "none.log", p / "out5", {}, guard_log=p / "guard" / "guard.jsonl") == 2,
              "triage: an unsafe route exits 2 (tool error), not 1")
        report = (p / "out5" / "report.md").read_text()
        check("unsafe route reached" in report and "EXCLUDED_ROUTES" in report, "triage: the report names the unsafe route")
    check(kinds_of(_case("U1", "GET", "/api/q", [_fail("max_response_time", "GET /api/q")], 200, b"{}"))
          == [("check max_response_time", "GET /api/q")],
          "triage: a failure from a check the triage does not know is still a finding")
    run_sandbox_selftest(check)
    if e2e:
        _e2e_selftest(check)
    else:
        print("note: run.sh end-to-end checks not run (selftest --e2e; run.sh --selftest runs them)")
    print("selftest:", "FAILED" if errors else "passed", f"({len(errors)} failures)")
    return 1 if errors else 0


# ---------------------------------------------------------------- cli

USAGE_EXIT = 64


def main(argv: list[str]) -> int:
    if not argv:
        print(__doc__)
        return USAGE_EXIT
    cmd, args = argv[0], argv[1:]
    if cmd == "selftest":
        return selftest(e2e="--e2e" in args)
    if cmd == "scan":
        routes = scan_app(pathlib.Path(args[0]))
        pathlib.Path(args[1]).write_text(json.dumps(routes, indent=0), encoding="utf-8")
        print(f"{len(routes)} routes; {sum(1 for r in routes if r['hits'])} with risky hits")
        return 0
    if cmd == "changed":
        repo, base, head, scan_json, out = args
        routes = json.loads(pathlib.Path(scan_json).read_text(encoding="utf-8"))
        sel, why = plan_changed(routes, git_changed_lines(repo, base, head))
        pathlib.Path(out).write_text(json.dumps({"selected": sel, "full_run_reason": why}, indent=0), encoding="utf-8")
        print(f"changed routes: {len(sel)}")
        for r in sel:
            print(f"  {r['method']} {r['path']}  ({r['file']}:{r['func']})")
        if why:
            print(f"full run instead: {why}")
        return 0
    if cmd == "filter":
        plan = None
        if "--only" in args:
            i = args.index("--only")
            plan = json.loads(pathlib.Path(args[i + 1]).read_text(encoding="utf-8"))
            args = args[:i] + args[i + 2:]
        schema_p, scan_json, out_schema, out_excluded = args
        schema = json.loads(pathlib.Path(schema_p).read_text(encoding="utf-8"))
        routes = json.loads(pathlib.Path(scan_json).read_text(encoding="utf-8"))
        only = None
        mode = "full run"
        if plan is not None:
            if plan["full_run_reason"]:
                mode = f"full run, because {plan['full_run_reason']}"
            else:
                only = {(r["method"], normalize_path(r["path"])) for r in plan["selected"]}
                mode = "changed routes only"
        filtered, excluded, kept, not_selected, reasons = filter_schema(schema, routes, only)
        lines = []
        if only is not None:
            for label in sorted(f"{m} {p}" for m, p in only):
                state = "fuzzed" if label in kept else "EXCLUDED by the safety rule" if label in excluded else "not in schema"
                lines.append(f"  {label}: {state}")
            if not kept:
                mode = "full run, because every changed route is excluded by the safety rule"
                filtered, excluded, kept, not_selected, reasons = filter_schema(schema, routes)
        pathlib.Path(out_schema).write_text(json.dumps(filtered), encoding="utf-8")
        pathlib.Path(out_excluded).write_text("".join(f"{e}\t{reasons[e]}\n" for e in excluded), encoding="utf-8")
        print(f"excluded {len(excluded)} kept {len(kept)}" + (f" not-selected {len(not_selected)}" if not_selected else ""))
        print(f"mode: {mode}")
        for line in lines:
            print(line)
        return 0
    if cmd == "triage":
        ndjson, server_log, out_dir = args[:3]
        meta: dict[str, str] = {}
        routes_json = guard_log = None
        st_rc: str | None = None
        kept: int | None = None
        rest = args[3:]
        while rest:
            a = rest.pop(0)
            if a in ("--routes", "--guard", "--st-rc", "--kept"):
                if not rest:
                    raise ValueError(f"{a} needs a value")
                value = rest.pop(0)
                if a == "--routes":
                    routes_json = pathlib.Path(value)
                elif a == "--guard":
                    guard_log = pathlib.Path(value)
                elif a == "--st-rc":
                    st_rc = value
                else:
                    kept = int(value)
                continue
            key, sep, value = a.partition("=")
            meta[key if sep else "note"] = value if sep else a
        return run_triage(pathlib.Path(ndjson), pathlib.Path(server_log), pathlib.Path(out_dir), meta,
                          routes_json, guard_log, st_rc, kept)
    print(__doc__)
    return USAGE_EXIT


def _main_exit_code(argv: list[str]) -> int:
    """Run main; a crash exits 2, so it is never mistaken for exit 1 (findings)."""
    try:
        return main(argv)
    except (OSError, ValueError, KeyError, TypeError, IndexError, subprocess.CalledProcessError) as exc:
        import traceback
        traceback.print_exc()
        print(f"api_fuzz: tool error: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 2
