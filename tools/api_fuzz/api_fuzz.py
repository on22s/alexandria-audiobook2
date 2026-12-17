"""Schemathesis route check helper: route scan, schema filter, changed routes, triage.

Standard library only, so it runs under app/env or any Python 3.10+.
tools/api_fuzz/run.sh drives it; see tools/api_fuzz/README.md.

Subcommands:
  scan     APP_DIR OUT_JSON                  AST scan of app/routers/*.py
  changed  REPO BASE HEAD SCAN_JSON OUT_JSON routes whose handler changed BASE..HEAD
  filter   SCHEMA SCAN_JSON OUT_SCHEMA OUT_EXCLUDED [--only CHANGED_JSON]
  triage   NDJSON SERVER_LOG OUT_DIR         report.md + summary.json; exit 1 on findings
  selftest                                   offline checks of filter and triage
"""

from __future__ import annotations

import ast
import base64
import collections
import json
import pathlib
import re
import shlex
import subprocess  # nosec B404 - runs git with a fixed argument list
import sys
import tempfile

HTTP_METHODS = ("get", "post", "put", "delete", "patch", "head")

# The exclusion rule lives here and nowhere else. A route is excluded when its
# handler, or a same-module function it calls by name, mentions one of these
# (GPU lock, background tasks, threads, subprocess, TTS, LLM clients, network,
# ssh), or when its path matches PATH_WORDS. Taken from the 2026-12-17 trial.
RISKY_CALLS = re.compile(
    r"check_global_gpu_lock|reserve_background_task|add_task|BackgroundTasks|threading\.Thread"
    r"|subprocess|Popen|_stream_subprocess|run_in_executor|TTSEngine|get_engine|load_model"
    r"|_make_llm_client|OpenAI\(|requests\.(post|get)|httpx|ssh|start_task|launch|\.generate\(|create_task"
)
PATH_WORDS = re.compile(
    r"/start\b|generat|/train|preview|design|/test\b|optimi|benchmark|suggest|/tts|transcri|asr|whisper"
    r"|render|voicelab|preparer|dataset_builder|lmstudio|/llm|/stream|gpu|/events|audition|/play"
    r"|translated_edition|/shutdown|/restart|/update|nickname|persona|cast_list|review_script|explain"
    r"|readalo|drift|outlier|merge|export|/download_model|/models/.*/(load|download)|ssh|thunder"
)
# Plain reads whose handler mentions a risky name only in a branch they never take.
SAFE_GETS = {"/api/config", "/api/sound_design/candidates"}

# Schemathesis checks whose failures are expected for this app (report "S-FA"):
# FastAPI routes do not declare the HTTPExceptions they raise, HEAD has no Allow
# header, and "/" and the favicon are not JSON.
NOISE_CHECKS = {
    "status_code_conformance": "Undocumented HTTP status code",
    "positive_data_acceptance": "API rejected schema-compliant request",
    "allow_header_conformance": "Invalid Allow header",
    "unsupported_method": "Unsupported methods",
    "content_type_conformance": "Undocumented Content-Type",
}
SERVER_ERROR_CHECK = "not_a_server_error"
CONTRACT_CHECK = "response_schema_conformance"


# ---------------------------------------------------------------- scan

def _router_prefixes(tree: ast.Module) -> dict[str, str]:
    """Map each `name = APIRouter(prefix=...)` variable to its prefix."""
    prefixes = {}
    for node in ast.walk(tree):
        if (
            isinstance(node, ast.Assign)
            and isinstance(node.value, ast.Call)
            and isinstance(node.value.func, ast.Name)
            and node.value.func.id == "APIRouter"
        ):
            prefix = ""
            for kw in node.value.keywords:
                if kw.arg == "prefix" and isinstance(kw.value, ast.Constant):
                    prefix = str(kw.value.value)
            for target in node.targets:
                if isinstance(target, ast.Name):
                    prefixes[target.id] = prefix
    return prefixes


def _route_methods(dec: ast.Call) -> list[str]:
    assert isinstance(dec.func, ast.Attribute)  # nosec B101 - checked by caller
    if dec.func.attr != "api_route":
        return [dec.func.attr.upper()]
    for kw in dec.keywords:
        if kw.arg == "methods" and isinstance(kw.value, (ast.List, ast.Tuple)):
            return [str(e.value).upper() for e in kw.value.elts if isinstance(e, ast.Constant)]
    return ["GET"]


def scan_source(src: str, file_name: str) -> list[dict]:
    """Return one record per (method, path) route defined in one router module."""
    tree = ast.parse(src)
    prefixes = _router_prefixes(tree)
    funcs = {
        n.name: n for n in ast.walk(tree) if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))
    }
    out = []
    for n in funcs.values():
        for dec in n.decorator_list:
            if not (
                isinstance(dec, ast.Call)
                and isinstance(dec.func, ast.Attribute)
                and dec.func.attr in (*HTTP_METHODS, "api_route")
                and dec.args
                and isinstance(dec.args[0], ast.Constant)
            ):
                continue
            body = ast.get_source_segment(src, n) or ""
            called = {
                c.func.id for c in ast.walk(n) if isinstance(c, ast.Call) and isinstance(c.func, ast.Name)
            }
            body += "".join(ast.get_source_segment(src, funcs[c]) or "" for c in sorted(called) if c in funcs)
            hits = sorted({m.group(0) for m in RISKY_CALLS.finditer(body)})
            start = min([n.lineno] + [d.lineno for d in n.decorator_list])
            owner = dec.func.value
            prefix = prefixes.get(owner.id, "") if isinstance(owner, ast.Name) else ""
            for method in _route_methods(dec):
                out.append({
                    "method": method,
                    "path": prefix + str(dec.args[0].value),
                    "file": file_name,
                    "func": n.name,
                    "start": start,
                    "end": n.end_lineno or n.lineno,
                    "hits": hits,
                })
    return out


def scan_app(app_dir: pathlib.Path) -> list[dict]:
    routes = []
    for f in sorted((app_dir / "routers").glob("*.py")):
        routes += scan_source(f.read_text(encoding="utf-8"), f"app/routers/{f.name}")
    return routes


# ---------------------------------------------------------------- changed

def parse_changed_lines(diff_text: str) -> dict[str, set[int]]:
    """Map each file in a `git diff -U0` to the new-side lines its hunks touch.

    A pure deletion touches no new line, so it is recorded as the line it sits
    after (and the one following), which is inside the handler it was cut from.
    """
    changed: dict[str, set[int]] = collections.defaultdict(set)
    current = None
    for line in diff_text.splitlines():
        if line.startswith("+++ "):
            target = line[4:]
            current = target[2:] if target.startswith("b/") else None
            continue
        m = re.match(r"@@ -\d+(?:,\d+)? \+(\d+)(?:,(\d+))? @@", line)
        if m and current:
            start, count = int(m.group(1)), int(m.group(2) or "1")
            if count == 0:
                changed[current].update({start, start + 1})
            else:
                changed[current].update(range(start, start + count))
    return dict(changed)


def select_changed(routes: list[dict], changed: dict[str, set[int]]) -> list[dict]:
    return [
        r for r in routes
        if any(r["start"] <= ln <= r["end"] for ln in changed.get(r["file"], ()))
    ]


def git_changed_lines(repo: str, base: str, head: str) -> dict[str, set[int]]:
    diff = subprocess.run(  # nosec B603 B607 - fixed git argv, no shell
        ["git", "-C", repo, "diff", "-U0", "--no-color", "--no-ext-diff", base, head, "--", "app/routers"],
        check=True, capture_output=True, text=True,
    ).stdout
    return parse_changed_lines(diff)


# ---------------------------------------------------------------- filter

def filter_schema(schema: dict, routes: list[dict], only: set[tuple[str, str]] | None = None):
    """Drop risky operations (and, with `only`, everything not in it) from an OpenAPI schema.

    Returns (filtered_schema, excluded, kept, not_selected): lists of "METHOD path".
    """
    risky = {(r["method"], r["path"]) for r in routes if r["hits"]}
    schema = json.loads(json.dumps(schema))
    excluded, kept, not_selected = [], [], []
    for path, ops in list(schema.get("paths", {}).items()):
        for m in [k for k in ops if k in HTTP_METHODS]:
            key = (m.upper(), path)
            label = f"{key[0]} {path}"
            is_risky = key in risky and not (key[0] == "GET" and path in SAFE_GETS)
            if is_risky or PATH_WORDS.search(path):
                excluded.append(label)
                del ops[m]
            elif only is not None and key not in only:
                not_selected.append(label)
                del ops[m]
            else:
                kept.append(label)
        if not any(k in ops for k in HTTP_METHODS):
            del schema["paths"][path]
    return schema, sorted(excluded), sorted(kept), sorted(not_selected)


# ---------------------------------------------------------------- triage

def _response_of(interaction: dict | None) -> dict | None:
    return (interaction or {}).get("response")


def _body_bytes(blob) -> bytes:
    if isinstance(blob, dict) and "$base64" in blob:
        return base64.b64decode(blob["$base64"])
    if isinstance(blob, str):
        return blob.encode()
    return b""


def is_deliberate_5xx(status: int, body: bytes) -> bool:
    """A non-500 5xx that the app raised on purpose (JSON with `detail`), e.g. Calibre's 503."""
    if status == 500:
        return False
    try:
        data = json.loads(body)
    except ValueError:
        return False
    return isinstance(data, dict) and "detail" in data


def curl_for(interaction: dict) -> str:
    req = interaction.get("request") or {}
    parts = ["curl", "-sS", "-X", req.get("method", "GET")]
    for name, values in (req.get("headers") or {}).items():
        if name.lower() in ("user-agent", "accept-encoding", "connection", "content-length", "accept"):
            continue
        for v in values:
            parts += ["-H", f"{name}: {v}"]
    body = _body_bytes(req.get("body"))
    if body:
        parts += ["--data-binary", body.decode("utf-8", "backslashreplace")]
    parts.append(req.get("uri", ""))
    return " ".join(shlex.quote(p) for p in parts)


def read_diagnostics(log_text: str) -> list[dict]:
    """Server errors the app logged through AlexandriaDiagnostics (status >= 500)."""
    out = []
    for line in log_text.splitlines():
        _, sep, payload = line.partition("AlexandriaDiagnostics:")
        if not sep:
            continue
        try:
            rec = json.loads(payload)
        except ValueError:
            continue
        if isinstance(rec, dict) and int(rec.get("status_code") or 0) >= 500:
            out.append(rec)
    return out


def _app_frame(rec: dict) -> str:
    """The three deepest frames, innermost last: enough to see the raising call."""
    frames = (rec.get("traceback") or [])[-3:]
    return " > ".join(f"{f.get('file')}:{f.get('line')} {f.get('function')}" for f in frames)


def triage(events, log_text: str) -> dict:
    findings: dict[tuple, dict] = {}
    noise: collections.Counter = collections.Counter()
    noise_ops: dict[str, set] = collections.defaultdict(set)
    deliberate: dict[str, dict] = {}
    errored = []
    cases_total = 0

    def add_finding(kind, op, title, case_id, interaction, status=None):
        key = (kind, op, title)
        f = findings.setdefault(key, {
            "kind": kind, "operation": op, "title": title, "cases": 0,
            "statuses": set(), "example_case": case_id,
            "example_curl": curl_for(interaction) if interaction else "",
        })
        f["cases"] += 1
        if status is not None:
            f["statuses"].add(status)

    for ev in events:
        s = ev.get("ScenarioFinished")
        if not s:
            continue
        rec = s.get("recorder") or {}
        cases = rec.get("cases") or {}
        checks = rec.get("checks") or {}
        inters = rec.get("interactions") or {}
        scenario_errored = any(c.get("status") == "error" for cs in checks.values() for c in cs)
        for cid, node in cases.items():
            cases_total += 1
            value = node.get("value") or {}
            label = f"{value.get('method')} {value.get('path')}"
            case_checks = checks.get(cid) or []
            inter = inters.get(cid)
            resp = _response_of(inter)
            # Same rule as schemathesis.engine.statistic: these are the "errored" cases.
            if any(c.get("status") == "error" for c in case_checks) or (
                not case_checks and (scenario_errored or resp is None)
            ):
                phase = (value.get("meta") or {}).get("phase") or {}
                errored.append({
                    "case": cid, "operation": label, "phase": phase.get("name"),
                    "description": (phase.get("data") or {}).get("description", ""),
                    "request_sent": inter is not None,
                    "response": resp.get("status_code") if resp else None,
                })
                continue
            for c in case_checks:
                if c.get("status") != "failure":
                    continue
                name = c.get("name", "")
                failure = ((c.get("failure_info") or {}).get("failure") or {})
                op = failure.get("operation") or label
                status = resp.get("status_code") if resp else None
                if name in NOISE_CHECKS:
                    noise[NOISE_CHECKS[name]] += 1
                    noise_ops[NOISE_CHECKS[name]].add(op)
                elif name == SERVER_ERROR_CHECK:
                    if status is not None and is_deliberate_5xx(status, _body_bytes((resp or {}).get("content"))):
                        d = deliberate.setdefault(op, {"operation": op, "status": status, "cases": 0})
                        d["cases"] += 1
                    else:
                        add_finding("server error", op, failure.get("title") or "Server error", cid, inter, status)
                elif name == CONTRACT_CHECK:
                    add_finding("contract", op, failure.get("title") or "Response violates schema", cid, inter, status)
                else:
                    add_finding(f"check {name}", op, failure.get("title") or name, cid, inter, status)

    for e in errored:
        if e["request_sent"]:
            add_finding("errored (sent, no response)", e["operation"], e["description"] or "no response", e["case"], None)

    diag = collections.Counter()
    diag_where = {}
    for rec in read_diagnostics(log_text):
        if rec.get("status_code") != 500:
            continue
        key = (rec.get("operation", "?"), rec.get("error_type", "?"))
        diag[key] += 1
        diag_where.setdefault(key, _app_frame(rec))

    result_findings = []
    for f in sorted(findings.values(), key=lambda f: (f["kind"], f["operation"], f["title"])):
        f = dict(f)
        f["statuses"] = sorted(f["statuses"])
        result_findings.append(f)
    return {
        "cases": cases_total,
        "findings": result_findings,
        "server_error_groups": [
            {"operation": k[0], "error_type": k[1], "log_entries": n, "where": diag_where[k]}
            for k, n in sorted(diag.items())
        ],
        "noise": {k: {"failures": noise[k], "operations": len(noise_ops[k])} for k in sorted(noise)},
        "deliberate_5xx": sorted(deliberate.values(), key=lambda d: d["operation"]),
        "errored": errored,
    }


def render_report(res: dict, meta: dict) -> str:
    lines = ["# Schemathesis route check", ""]
    for k, v in meta.items():
        lines.append(f"- {k}: {v}")
    n = len(res["findings"])
    lines += ["", f"## Findings: {n}", ""]
    if n:
        lines += ["| kind | operation | check | cases | statuses | example case |", "|---|---|---|---:|---|---|"]
        for f in res["findings"]:
            lines.append(
                f"| {f['kind']} | `{f['operation']}` | {f['title']} | {f['cases']} | "
                f"{','.join(map(str, f['statuses']))} | {f['example_case']} |"
            )
        lines += ["", "Reproduce (first case of each finding):", ""]
        for f in res["findings"]:
            if f["example_curl"]:
                lines += [f"- `{f['operation']}` ({f['kind']}):", "", "  ```", f"  {f['example_curl']}", "  ```"]
    lines += ["", "## Server errors by app diagnostics (operation, error_type)", ""]
    if res["server_error_groups"]:
        lines += ["| operation | error_type | log entries | where |", "|---|---|---:|---|"]
        for g in res["server_error_groups"]:
            lines.append(f"| {g['operation']} | {g['error_type']} | {g['log_entries']} | {g['where']} |")
    else:
        lines.append("None.")
    lines += ["", "## Not findings", "", "Expected for this app (FastAPI does not declare raised HTTPExceptions):", ""]
    if res["noise"]:
        for k, v in res["noise"].items():
            lines.append(f"- {k}: {v['failures']} failures on {v['operations']} operations")
    else:
        lines.append("- none")
    lines += ["", "Deliberate 5xx (JSON `detail`, not 500):", ""]
    lines += [f"- `{d['operation']}`: {d['status']} x{d['cases']}" for d in res["deliberate_5xx"]] or ["- none"]
    lines += ["", f"Errored cases: {len(res['errored'])}", ""]
    for e in res["errored"]:
        sent = "request sent, no response" if e["request_sent"] else "never sent (client could not build the request)"
        lines.append(f"- {e['case']} `{e['operation']}` phase {e['phase']}: {e['description']} ({sent})")
    return "\n".join(lines) + "\n"


def run_triage(ndjson: pathlib.Path, server_log: pathlib.Path, out_dir: pathlib.Path, meta: dict) -> int:
    events = []
    with ndjson.open(encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                events.append(json.loads(line))
    log_text = server_log.read_text(encoding="utf-8", errors="replace") if server_log.exists() else ""
    res = triage(events, log_text)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "summary.json").write_text(json.dumps(res, indent=1, default=list), encoding="utf-8")
    (out_dir / "report.md").write_text(render_report(res, meta), encoding="utf-8")
    print(
        f"findings {len(res['findings'])}; noise {sum(v['failures'] for v in res['noise'].values())}; "
        f"deliberate 5xx {sum(d['cases'] for d in res['deliberate_5xx'])}; errored {len(res['errored'])}; "
        f"cases {res['cases']}"
    )
    return 1 if res["findings"] else 0


# ---------------------------------------------------------------- selftest

_SELFTEST_ROUTER = '''
from fastapi import APIRouter
from core import check_global_gpu_lock
router = APIRouter()
pref = APIRouter(prefix="/api/pref")

def _admit():
    check_global_gpu_lock("audio")

@router.post("/api/audio/run")
async def run_audio():
    _admit()

@router.get("/api/books")
async def list_books():
    return []

@pref.get("/thing")
async def pref_thing():
    check_global_gpu_lock("x")
'''


def _case(cid, method, path, checks, status, body, sent=True):
    inter = {
        "request": {"method": method, "uri": f"http://127.0.0.1:1{path}", "headers": {}},
        "response": {"status_code": status, "content": {"$base64": base64.b64encode(body).decode()}},
    }
    return cid, {"value": {"method": method, "path": path, "id": cid}}, checks, inter if sent else None


def _scenario(*cases):
    rec = {"cases": {}, "checks": {}, "interactions": {}}
    for cid, node, checks, inter in cases:
        rec["cases"][cid] = node
        if checks:
            rec["checks"][cid] = checks
        if inter:
            rec["interactions"][cid] = inter
    return {"ScenarioFinished": {"recorder": rec}}


def _fail(name, op, title="t"):
    return {"name": name, "status": "failure", "failure_info": {"failure": {"operation": op, "title": title}}}


def selftest() -> int:
    errors = []

    def check(cond, msg):
        print(("ok   " if cond else "FAIL ") + msg)
        if not cond:
            errors.append(msg)

    routes = scan_source(_SELFTEST_ROUTER, "app/routers/x.py")
    by = {(r["method"], r["path"]): r for r in routes}
    check(bool(by[("POST", "/api/audio/run")]["hits"]), "scan: a handler whose helper takes the GPU lock is risky")
    check(not by[("GET", "/api/books")]["hits"], "scan: a plain read route has no risky hits")
    check(("GET", "/api/pref/thing") in by, "scan: APIRouter(prefix=...) is applied to the path")
    schema = {"paths": {
        "/api/audio/run": {"post": {}},
        "/api/books": {"get": {}},
        "/api/pref/thing": {"get": {}},
        "/api/export/zip": {"get": {}},
    }}
    filtered, excluded, kept, _ = filter_schema(schema, routes)
    check("POST /api/audio/run" in excluded, "filter: excludes the GPU route")
    check("GET /api/pref/thing" in excluded, "filter: excludes the prefixed GPU route")
    check("GET /api/export/zip" in excluded, "filter: excludes a path-word route")
    check(kept == ["GET /api/books"] and "/api/books" in filtered["paths"], "filter: keeps the plain read route")
    _, _, kept_only, not_sel = filter_schema(schema, routes, only=set())
    check(kept_only == [] and not_sel == ["GET /api/books"], "filter --only: unselected safe routes are dropped")

    diff = "+++ b/app/routers/x.py\n@@ -14,0 +15,2 @@\n+    x\n+    y\n"
    lines = parse_changed_lines(diff)
    check(lines == {"app/routers/x.py": {15, 16}}, "changed: parses new-side hunk lines")
    sel = {(r["method"], r["path"]) for r in select_changed(routes, lines)}
    check(sel == {("GET", "/api/books")}, "changed: maps changed lines to the handler that holds them")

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
    res = triage(events, log)
    kinds = {(f["kind"], f["operation"]) for f in res["findings"]}
    check(("server error", "DELETE /api/v/{x}") in kinds, "triage: a 500 is a finding")
    check(("contract", "POST /api/v") in kinds, "triage: a schema violation is a contract finding")
    check(res["noise"].get(NOISE_CHECKS[sc], {}).get("failures") == 1, "triage: an undocumented 409 counts as noise")
    check(not any(f["operation"].endswith("calibre/config") for f in res["findings"]), "triage: deliberate 503 is not a finding")
    check(res["deliberate_5xx"] and res["deliberate_5xx"][0]["status"] == 503, "triage: deliberate 503 is listed")
    check(len(res["findings"]) == 2, "triage: exactly the 500 and the contract violation are findings")
    check([e["case"] for e in res["errored"]] == ["A5"] and not res["errored"][0]["request_sent"],
          "triage: names the errored case and that it was never sent")
    check(res["server_error_groups"] == [{"operation": "delete_v", "error_type": "FileNotFoundError",
                                          "log_entries": 1, "where": ""}], "triage: groups diagnostics by operation and error_type")
    with tempfile.TemporaryDirectory() as tmp:
        p = pathlib.Path(tmp)
        (p / "r.ndjson").write_text("\n".join(json.dumps(e) for e in events) + "\n", encoding="utf-8")
        (p / "server.log").write_text(log + "\n", encoding="utf-8")
        rc = run_triage(p / "r.ndjson", p / "server.log", p / "out", {"commit": "selftest"})
        check(rc == 1 and "## Findings: 2" in (p / "out" / "report.md").read_text(), "triage: exits 1 and writes report")
        clean = [_scenario(_case("B1", "GET", "/api/v", [_fail(sc, "GET /api/v")], 404, b'{"detail":"no"}'))]
        (p / "c.ndjson").write_text(json.dumps(clean[0]) + "\n", encoding="utf-8")
        check(run_triage(p / "c.ndjson", p / "none.log", p / "out2", {}) == 0, "triage: exits 0 on noise only")
        check(_main_exit_code(["triage", str(p / "missing.ndjson"), str(p / "none.log"), str(p / "o3")]) == 2,
              "cli: a helper crash exits 2, not 1 (findings)")
    print("selftest:", "FAILED" if errors else "passed", f"({len(errors)} failures)")
    return 1 if errors else 0


# ---------------------------------------------------------------- cli

def main(argv: list[str]) -> int:
    if not argv:
        print(__doc__)
        return 2
    cmd, args = argv[0], argv[1:]
    if cmd == "selftest":
        return selftest()
    if cmd == "scan":
        routes = scan_app(pathlib.Path(args[0]))
        pathlib.Path(args[1]).write_text(json.dumps(routes, indent=0), encoding="utf-8")
        print(f"{len(routes)} routes; {sum(1 for r in routes if r['hits'])} with risky hits")
        return 0
    if cmd == "changed":
        repo, base, head, scan_json, out = args
        routes = json.loads(pathlib.Path(scan_json).read_text(encoding="utf-8"))
        sel = select_changed(routes, git_changed_lines(repo, base, head))
        pathlib.Path(out).write_text(json.dumps(sel, indent=0), encoding="utf-8")
        print(f"changed routes: {len(sel)}")
        for r in sel:
            print(f"  {r['method']} {r['path']}  ({r['file']}:{r['func']})")
        return 0
    if cmd == "filter":
        only = None
        if "--only" in args:
            i = args.index("--only")
            only = {(r["method"], r["path"]) for r in json.loads(pathlib.Path(args[i + 1]).read_text(encoding="utf-8"))}
            args = args[:i] + args[i + 2:]
        schema_p, scan_json, out_schema, out_excluded = args
        schema = json.loads(pathlib.Path(schema_p).read_text(encoding="utf-8"))
        routes = json.loads(pathlib.Path(scan_json).read_text(encoding="utf-8"))
        filtered, excluded, kept, not_selected = filter_schema(schema, routes, only)
        pathlib.Path(out_schema).write_text(json.dumps(filtered), encoding="utf-8")
        pathlib.Path(out_excluded).write_text("\n".join(excluded) + "\n", encoding="utf-8")
        print(f"excluded {len(excluded)} kept {len(kept)}" + (f" not-selected {len(not_selected)}" if only is not None else ""))
        if only is not None:
            for label in sorted(f"{m} {p}" for m, p in only):
                state = "fuzzed" if label in kept else "EXCLUDED by the safety rule" if label in excluded else "not in schema"
                print(f"  {label}: {state}")
        return 0
    if cmd == "triage":
        ndjson, server_log, out_dir = args[:3]
        meta = {}
        for a in args[3:]:
            key, sep, value = a.partition("=")
            meta[key if sep else "note"] = value if sep else a
        return run_triage(pathlib.Path(ndjson), pathlib.Path(server_log), pathlib.Path(out_dir), meta)
    print(__doc__)
    return 2


def _main_exit_code(argv: list[str]) -> int:
    """Run main; a crash exits 2, so it is never mistaken for exit 1 (findings)."""
    try:
        return main(argv)
    except (OSError, ValueError, KeyError, TypeError, IndexError, subprocess.CalledProcessError) as exc:
        import traceback
        traceback.print_exc()
        print(f"api_fuzz: tool error: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(_main_exit_code(sys.argv[1:]))
