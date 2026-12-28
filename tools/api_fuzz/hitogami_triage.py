"""The triage of api_fuzz.py: read what one run left behind and write report.md and summary.json."""

from __future__ import annotations

import base64
import collections
import hashlib
import json
import os
import pathlib
import shlex
import sys
import urllib.parse

from hitogami_routes import SANDBOX, normalize_path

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
# The only 5xx answers that are not findings: (operation, status) -> why it is deliberate.
# Unused while the Calibre routes are excluded by the scan (they reach `keyring`);
# kept so the rule is ready if they are ever fuzzed.
DELIBERATE_5XX = {
    ("POST /api/calibre/config", 503):
        "Calibre password store unavailable: the server has no OS keyring (JSON detail)",
}


# ---------------------------------------------------------------- triage

def _response_of(interaction: dict | None) -> dict | None:
    return (interaction or {}).get("response")


def _body_bytes(blob) -> bytes:
    if isinstance(blob, dict) and "$base64" in blob:
        return base64.b64decode(blob["$base64"])
    if isinstance(blob, str):
        return blob.encode()
    return b""


def is_deliberate_5xx(operation: str, status: int, body: bytes) -> bool:
    """Only an (operation, status) pair in DELIBERATE_5XX, answered with JSON `detail`."""
    if (operation, status) not in DELIBERATE_5XX:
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


def read_diagnostics(lines):
    """Server errors the app logged through AlexandriaDiagnostics (status >= 500), one at a time from LINES."""
    for line in lines:
        _, sep, payload = line.partition("AlexandriaDiagnostics:")
        if not sep:
            continue
        try:
            rec = json.loads(payload)
            status = int(rec.get("status_code") or 0) if isinstance(rec, dict) else 0
        except (ValueError, TypeError, AttributeError):
            continue
        if status >= 500:
            yield rec


def _app_frame(rec: dict) -> str:
    """The three deepest frames, innermost last: enough to see the raising call."""
    frames = (rec.get("traceback") or [])[-3:]
    return " > ".join(f"{f.get('file')}:{f.get('line')} {f.get('function')}" for f in frames)


def too_large(*paths: pathlib.Path) -> list[str]:
    """Inputs over sandbox.FILE_MAX bytes, which the triage refuses to read (a sparse file costs no disk
    inside the sandbox but its full size in memory here)."""
    big = []
    for p in paths:
        try:
            size = p.stat().st_size
        except OSError:
            continue
        if size > SANDBOX.FILE_MAX:
            big.append(f"{p} is {size} bytes, more than {SANDBOX.FILE_MAX}")
    return big


# The triage streams what the sandbox wrote and keeps only counts and a bounded number of groups, so its memory
# does not grow with the number of records (run.sh also runs it under sandbox.py's "reader" scope).
LINE_MAX = 4 << 20  # one server.log or guard log line
EVENT_MAX = 64 << 20  # one Schemathesis event; a full run's largest is about 20 MB
RECORDS_MAX = 100_000  # guard records, and AlexandriaDiagnostics 5xx records; a full run has 1 and about 3,800
GROUPS_MAX = 1_000  # distinct guard or diagnostics groups kept
FIELD_MAX = 500  # characters kept from a record field the triage groups by


class LogLines:
    """PATH's lines (those KEEP accepts, if given), one at a time; after a pass, .skipped counts the lines longer
    than LINE_MAX that were skipped.

    Read in 1 MiB blocks with NUL bytes dropped, so a sparse hole the server made in its own log costs
    neither memory here nor the record that follows it."""

    def __init__(self, path: pathlib.Path, keep=None, line_max: int = LINE_MAX):
        self.path, self.keep, self.line_max, self.skipped = path, keep, line_max, 0

    def __iter__(self):
        self.skipped, buf, too_long = 0, b"", False
        with self.path.open("rb") as fh:
            while True:
                chunk = fh.read(1 << 20)
                parts = (buf + chunk.replace(b"\0", b"")).split(b"\n") if chunk else [buf]
                buf = parts.pop() if chunk else b""
                for raw in parts:
                    if too_long:
                        too_long = False  # the tail of a line already skipped
                        continue
                    if len(raw) > self.line_max:  # ended inside the block that took it past line_max
                        self.skipped += 1
                        continue
                    text = raw.decode("utf-8", errors="replace")
                    if self.keep is None or self.keep(text):
                        yield text
                if len(buf) > self.line_max:
                    self.skipped += 0 if too_long else 1
                    buf, too_long = b"", True
                if not chunk:
                    break


class Events:
    """Schemathesis' ndjson events, read again on every pass, one line at a time. After a pass, .problems names
    what could not be read (a line over EVENT_MAX, or one that is not a JSON object): the run is then incomplete."""

    def __init__(self, path: pathlib.Path):
        self.lines, self.problems = LogLines(path, line_max=EVENT_MAX), []

    def __iter__(self):
        self.problems, bad = [], 0
        for line in self.lines:
            if not line.strip():
                continue
            try:
                ev = json.loads(line)
            except ValueError:
                ev = None
            if isinstance(ev, dict):
                yield ev
            else:
                bad += 1
        if self.lines.skipped:
            self.problems.append(f"{self.lines.skipped} Schemathesis events over {EVENT_MAX} bytes were not read")
        if bad:
            self.problems.append(f"{bad} Schemathesis ndjson lines are not JSON objects")


def _clip(v):
    return v[:FIELD_MAX] if isinstance(v, str) else v


class GuardRecords:
    """The runtime guard's records in PATH, one at a time (LogLines: NULs dropped); after a pass, .skipped counts
    the guard lines over LINE_MAX that were not read (one could be a refusal, so the run is then incomplete)."""

    def __init__(self, path: pathlib.Path):
        self.lines = LogLines(path)

    def __iter__(self):
        return (rec for rec in map(_json_or_none, self.lines) if isinstance(rec, dict))

    @property
    def skipped(self) -> int:
        return self.lines.skipped


def guard_records(path: pathlib.Path):
    """GuardRecords for PATH, or None when the file is missing."""
    return GuardRecords(path) if path.exists() else None


def _json_or_none(line: str):
    try:
        return json.loads(line)
    except ValueError:
        return None


def _guard_route(rec: dict, routes: list[dict]) -> str:
    """The route a guard record came from: the route being served, else the outermost handler frame."""
    if rec.get("route"):
        return normalize_path(rec["route"])
    by_func = collections.defaultdict(list)
    for r in routes:
        by_func[(r["file"], r["func"])].append(f"{r['method']} {r['path']}")
    for frame in rec.get("route_frames") or []:
        fname, _, func = frame.rsplit(":", 2)
        labels = by_func.get((f"app/{fname}", func))
        if labels:
            return " | ".join(sorted(labels))
    where = (rec.get("app_frames") or rec.get("stack") or ["?"])[-1]
    return f"no route handler on the stack (innermost app frame {where}, phase {rec.get('phase')})"


def triage_guard(records, routes: list[dict]) -> dict:
    """Group the guard's RECORDS (an iterable, read once; None: no guard log). "overflow" names why reading
    stopped early (more than RECORDS_MAX records or GROUPS_MAX groups), which makes the run a tool error."""
    if records is None:
        return {"active": False, "unsafe": [], "allowed": [], "overflow": ""}
    active, overflow, n = False, "", 0
    unsafe: dict[str, dict] = {}
    allowed = collections.Counter()
    for rec in records:
        n += 1
        if n > RECORDS_MAX or len(unsafe) + len(allowed) >= GROUPS_MAX:
            overflow = (f"the guard log holds more than {RECORDS_MAX} records or {GROUPS_MAX} distinct groups; "
                        "the triage stopped reading it")
            break
        if rec.get("kind") == "installed":
            active = True
            continue
        if not rec.get("refused"):
            allowed[(_clip(rec.get("kind")), _clip(rec.get("detail")), _clip(rec.get("phase")))] += 1
            continue
        route = _clip(_guard_route(rec, routes))
        u = unsafe.setdefault(route, {"route": route, "reached": set(), "count": 0,
                                      "example_stack": [_clip(f) for f in (rec.get("stack") or [])[-20:]]})
        if len(u["reached"]) < 20:
            u["reached"].add(_clip(f"{rec.get('kind')} {rec.get('detail')}"))
        u["count"] += 1
    return {
        "active": active,
        "unsafe": [dict(u, reached=sorted(u["reached"])) for _, u in sorted(unsafe.items())],
        "allowed": [{"kind": k[0], "detail": k[1], "phase": k[2], "count": n} for k, n in sorted(allowed.items(), key=str)],
        "overflow": overflow,
    }


# Schemathesis phases that run every selected operation once each (stateful runs links, not operations).
PER_OPERATION_PHASES = ("examples", "coverage", "fuzzing")


def check_run_complete(events, st_rc: str | None = None, kept: int | None = None) -> list[str]:
    """Reasons the Schemathesis run is not a complete result. Empty when it is.

    A run that exits early, crashes, is killed, or finishes fewer scenarios
    than its own plan (operations selected x per-operation phases started) is
    not a clean pass, whatever its findings say.
    """
    if kept == 0:
        return []  # nothing was fuzzed, by plan
    reasons = []
    if st_rc is not None and st_rc not in ("0", "1"):
        reasons.append(f"Schemathesis exited {st_rc} (only 0 and 1 mean it finished)")
    counts: collections.Counter = collections.Counter()
    selected = None
    phases_on = []
    stop = None
    per_phase: collections.Counter = collections.Counter()
    for ev in events:
        kind = next(iter(ev), "")
        counts[kind] += 1
        body = ev.get(kind) or {}
        if kind == "LoadingFinished":
            selected = ((body.get("statistic") or {}).get("operations") or {}).get("selected")
        elif kind == "PhaseStarted":
            phase = body.get("phase") or {}
            if phase.get("is_enabled") and phase.get("name") in PER_OPERATION_PHASES:
                phases_on.append(phase["name"])
        elif kind == "ScenarioFinished":
            per_phase[body.get("phase")] += 1
        elif kind == "EngineFinished":
            stop = body.get("stop_reason")
        elif kind == "FatalError":
            exc = body.get("exception") or {}
            reasons.append(f"Schemathesis FatalError: {exc.get('type', '?')}: {str(exc.get('message', ''))[:200]}")
    if not counts["EngineFinished"]:
        reasons.append("no EngineFinished event: Schemathesis stopped before it finished")
    elif stop != "completed":
        reasons.append(f"Schemathesis stopped early (stop_reason {stop})")
    if counts["ScenarioStarted"] != counts["ScenarioFinished"]:
        reasons.append(f"{counts['ScenarioStarted'] - counts['ScenarioFinished']} scenarios started and never finished")
    if selected is None:
        reasons.append("no LoadingFinished event: the plan (operations selected) is unknown")
    else:
        if kept is not None and selected != kept:
            reasons.append(f"Schemathesis selected {selected} operations, the filtered schema has {kept}")
        for phase in phases_on:
            if per_phase[phase] < selected:
                reasons.append(f"phase {phase} finished {per_phase[phase]} of {selected} operations")
    return reasons


def _path_ids(uri: str) -> set[str]:
    """The diagnostics resource_id the app would log for this request (sha256 of the path, 16 hex)."""
    path = urllib.parse.urlsplit(uri).path
    return {hashlib.sha256(os.fsencode(p)).hexdigest()[:16] for p in (path, urllib.parse.unquote(path))}


def triage(events, log_lines, routes: list[dict] | None = None,
           st_rc: str | None = None, kept: int | None = None) -> dict:
    """EVENTS: Schemathesis' events (iterated twice); LOG_LINES: server.log's lines (iterated once)."""
    findings: dict[tuple, dict] = {}
    noise: collections.Counter = collections.Counter()
    noise_ops: dict[str, set] = collections.defaultdict(set)
    deliberate: dict[tuple, dict] = {}
    errored = []
    untested = []
    labels_by_path_id: dict[str, set] = collections.defaultdict(set)
    cases_total = 0

    def add_finding(kind, op, title, case_id, interaction, status=None, count=1):
        key = (kind, op, title)
        f = findings.setdefault(key, {
            "kind": kind, "operation": op, "title": title, "cases": 0,
            "statuses": set(), "example_case": case_id,
            "example_curl": curl_for(interaction) if interaction else "",
        })
        f["cases"] += count
        if status is not None:
            f["statuses"].add(status)

    for ev in events:
        err = ev.get("NonFatalError")
        if err:
            value = err.get("value") or {}
            untested.append({"operation": err.get("label") or "?", "phase": err.get("phase"),
                             "error": f"{value.get('type', '?')}: {str(value.get('message', ''))[:200]}"})
            add_finding("untested (Schemathesis error)", err.get("label") or "?",
                        str(value.get("type") or "error"), "", None)
            continue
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
            if inter is not None:
                for pid in _path_ids((inter.get("request") or {}).get("uri", "")):
                    labels_by_path_id[pid].add(label)
            resp = _response_of(inter)
            status = resp.get("status_code") if resp else None
            failed = [c for c in case_checks if c.get("status") == "failure"]
            # Same rule as schemathesis.engine.statistic: these are the "errored" cases.
            if any(c.get("status") == "error" for c in case_checks) or (
                not case_checks and (scenario_errored or resp is None)
            ):
                phase = (value.get("meta") or {}).get("phase") or {}
                description = (phase.get("data") or {}).get("description", "")
                errored.append({
                    "case": cid, "operation": label, "phase": phase.get("name"),
                    "description": description, "request_sent": inter is not None, "response": status,
                })
                if inter is not None and resp is None:
                    add_finding("no response (request sent)", label, description or "no response", cid, inter)
                elif resp is not None and not failed and not (isinstance(status, int) and status >= 500):
                    add_finding("check errored", label, f"a check errored on a {status} response", cid, inter, status)
            # Any 5xx is a finding unless its (operation, status) pair is listed as deliberate,
            # whichever checks Schemathesis ran on the case.
            server_error = isinstance(status, int) and status >= 500
            if server_error:
                se = next((c for c in failed if c.get("name") == SERVER_ERROR_CHECK), None)
                title = (((se or {}).get("failure_info") or {}).get("failure") or {}).get("title") or "Server error"
                if is_deliberate_5xx(label, status, _body_bytes((resp or {}).get("content"))):
                    d = deliberate.setdefault((label, status), {
                        "operation": label, "status": status, "cases": 0, "why": DELIBERATE_5XX[(label, status)]})
                    d["cases"] += 1
                else:
                    add_finding("server error", label, title, cid, inter, status)
            for c in failed:
                name = c.get("name", "")
                failure = ((c.get("failure_info") or {}).get("failure") or {})
                op = failure.get("operation") or label
                if name in NOISE_CHECKS:
                    noise[NOISE_CHECKS[name]] += 1
                    noise_ops[NOISE_CHECKS[name]].add(op)
                elif name == SERVER_ERROR_CHECK:
                    if not server_error:  # a server error check that failed on a non-5xx (or missing) status
                        add_finding("server error", op, failure.get("title") or "Server error", cid, inter, status)
                elif name == CONTRACT_CHECK:
                    add_finding("contract", op, failure.get("title") or "Response violates schema", cid, inter, status)
                else:
                    add_finding(f"check {name}", op, failure.get("title") or name, cid, inter, status)

    labels_by_func = collections.defaultdict(set)
    for r in routes or []:
        labels_by_func[r["func"]].add(f"{r['method']} {r['path']}")
    answered = {f["operation"] for f in findings.values() if f["kind"] == "server error"}
    diag = collections.Counter()
    diag_where = {}
    log_only: collections.Counter = collections.Counter()
    diag_overflow = ""
    for n, rec in enumerate(read_diagnostics(log_lines), 1):
        if n > RECORDS_MAX or len(diag) >= GROUPS_MAX:
            diag_overflow = (f"server.log holds more than {RECORDS_MAX} AlexandriaDiagnostics 5xx records or "
                             f"{GROUPS_MAX} distinct groups; the triage stopped reading it")
            break
        status = int(rec.get("status_code") or 0)
        key = (_clip(str(rec.get("operation", "?"))), _clip(str(rec.get("error_type", "?"))), status)
        diag[key] += 1
        diag_where.setdefault(key, _clip(_app_frame(rec)))
        # The request path the app logged (as resource_id) names the route exactly; the
        # handler name alone can be shared by several routes (voices.py has five `update`s).
        by_name = labels_by_func.get(key[0], set())
        by_path = labels_by_path_id.get(rec.get("resource_id") or "", set())
        labels = (by_path & by_name) or by_path or by_name
        allowed = {d["operation"] for d in deliberate.values() if d["status"] == status}
        if labels and labels <= (answered | allowed):
            continue
        # The app logged a 5xx that no case reported for that route (for example a
        # streaming response that failed after its headers were sent).
        log_only[(" | ".join(sorted(labels)) or f"operation {key[0]}", key[1], status)] += 1
    for (name, err_type, status), n in sorted(log_only.items()):
        add_finding("server error (log only)", name, f"{err_type} ({status})", "", None, status, count=n)

    result_findings = []
    for f in sorted(findings.values(), key=lambda f: (f["kind"], f["operation"], f["title"])):
        f = dict(f)
        f["statuses"] = sorted(f["statuses"])
        result_findings.append(f)
    incomplete = check_run_complete(events, st_rc, kept)
    if diag_overflow:
        incomplete.append(diag_overflow)
    if kept and not cases_total:
        incomplete.append(f"no cases ran for {kept} kept operations")
    return {
        "cases": cases_total,
        "incomplete": incomplete,
        "untested": untested,
        "findings": result_findings,
        "server_error_groups": [
            {"operation": k[0], "error_type": k[1], "status": k[2], "log_entries": n, "where": diag_where[k]}
            for k, n in sorted(diag.items())
        ],
        "noise": {k: {"failures": noise[k], "operations": len(noise_ops[k])} for k in sorted(noise)},
        "deliberate_5xx": sorted(deliberate.values(), key=lambda d: (d["operation"], d["status"])),
        "errored": errored,
    }


def render_report(res: dict, meta: dict) -> str:
    lines = ["# Schemathesis route check", ""]
    for k, v in meta.items():
        lines.append(f"- {k}: {v}")
    guard = res.get("guard") or {}
    if guard.get("unsafe") or not guard.get("active", True):
        lines += ["", "## Tool error: unsafe route reached dangerous work", ""]
        if not guard.get("active", True):
            lines.append("The runtime guard did not record that it was installed. The run is not safe to trust.")
        for u in guard.get("unsafe", []):
            lines.append(f"- `{u['route']}` reached {'; '.join(u['reached'])} ({u['count']} refusals). "
                         "Add it to `EXCLUDED_ROUTES` in `tools/api_fuzz/api_fuzz.py`.")
        lines += ["", "The guard refused each one, so nothing ran. The findings below are not a full result."]
    if res.get("incomplete"):
        lines += ["", "## Tool error: the run or its triage is incomplete", ""]
        lines += [f"- {r}" for r in res["incomplete"]]
        lines += ["", "The findings below cover only the cases that ran. Read `schemathesis.log`, fix the cause "
                  "and run again; this is not a pass."]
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
    lines += ["", "## Server errors by app diagnostics (operation, error_type, status)", ""]
    if res["server_error_groups"]:
        lines += ["| operation | error_type | status | log entries | where |", "|---|---|---:|---:|---|"]
        for g in res["server_error_groups"]:
            lines.append(f"| {g['operation']} | {g['error_type']} | {g['status']} | {g['log_entries']} | {g['where']} |")
    else:
        lines.append("None.")
    lines += ["", "## Not findings", "", "Expected for this app (FastAPI does not declare raised HTTPExceptions):", ""]
    if res["noise"]:
        for k, v in res["noise"].items():
            lines.append(f"- {k}: {v['failures']} failures on {v['operations']} operations")
    else:
        lines.append("- none")
    lines += ["", "Deliberate 5xx (only the pairs listed in `DELIBERATE_5XX`):", ""]
    lines += [f"- `{d['operation']}`: {d['status']} x{d['cases']} ({d['why']})" for d in res["deliberate_5xx"]] or ["- none"]
    if res.get("untested"):
        lines += ["", "Operations Schemathesis could not test (each is also a finding):", ""]
        lines += [f"- `{u['operation']}` phase {u['phase']}: {u['error']}" for u in res["untested"]]
    lines += ["", f"Errored cases: {len(res['errored'])}", ""]
    untested_ops = {u["operation"] for u in res.get("untested") or []}
    for e in res["errored"]:
        if not e["request_sent"] and e["operation"] in untested_ops:
            how = "the request or its response failed; Schemathesis reported an error for this operation, listed above"
        elif not e["request_sent"]:
            how = "never sent (client could not build the request)"
        elif e["response"] is None:
            how = "request sent, no response"
        else:
            how = f"a check errored on a {e['response']} response"
        lines.append(f"- {e['case']} `{e['operation']}` phase {e['phase']}: {e['description']} ({how})")
    if guard.get("allowed"):
        lines += ["", "Runtime guard: allowed startup work", ""]
        lines += [f"- {a['kind']} {a['detail']} ({a['phase']}) x{a['count']}" for a in guard["allowed"]]
    return "\n".join(lines) + "\n"


def run_triage(ndjson: pathlib.Path, server_log: pathlib.Path, out_dir: pathlib.Path, meta: dict,
               routes_json: pathlib.Path | None = None, guard_log: pathlib.Path | None = None,
               st_rc: str | None = None, kept: int | None = None) -> int:
    """Write report.md and summary.json.

    Exit 0 clean, 1 findings, 2 tool error: an unsafe route, an inactive guard,
    an incomplete Schemathesis run, or output the triage could not read whole.
    """
    big = too_large(ndjson, server_log, *(p for p in (routes_json, guard_log) if p is not None))
    if big:
        for line in big:
            print(f"api_fuzz: tool error: {line}", file=sys.stderr)
        return 2
    events = Events(ndjson)
    log_lines = LogLines(server_log, keep=lambda ln: "AlexandriaDiagnostics:" in ln) if server_log.exists() else []
    routes = json.loads(routes_json.read_text(encoding="utf-8")) if routes_json else []
    res = triage(events, log_lines, routes, st_rc, kept)
    res["incomplete"] += events.problems
    if getattr(log_lines, "skipped", 0):
        print(f"api_fuzz: note: {log_lines.skipped} server.log lines over {LINE_MAX} bytes were not read",
              file=sys.stderr)
    if guard_log is not None:
        records = guard_records(guard_log)
        res["guard"] = triage_guard(records, routes)
        if res["guard"]["overflow"]:
            res["incomplete"].append(res["guard"]["overflow"])
        if records is not None and records.skipped:
            res["incomplete"].append(f"{records.skipped} guard log lines over {LINE_MAX} bytes were not read")
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "summary.json").write_text(json.dumps(res, indent=1, default=list), encoding="utf-8")
    (out_dir / "report.md").write_text(render_report(res, meta), encoding="utf-8")
    print(
        f"findings {len(res['findings'])}; noise {sum(v['failures'] for v in res['noise'].values())}; "
        f"deliberate 5xx {sum(d['cases'] for d in res['deliberate_5xx'])}; errored {len(res['errored'])}; "
        f"cases {res['cases']}"
    )
    for reason in res["incomplete"]:
        print(f"api_fuzz: tool error: incomplete run: {reason}", file=sys.stderr)
    tool_error = bool(res["incomplete"])
    guard = res.get("guard")
    if guard is not None:
        if not guard["active"]:
            print("api_fuzz: tool error: the runtime guard was not active in the server", file=sys.stderr)
            return 2
        for u in guard["unsafe"]:
            print(f"api_fuzz: tool error: unsafe route reached {'; '.join(u['reached'])}: {u['route']}; "
                  "add it to EXCLUDED_ROUTES in tools/api_fuzz/api_fuzz.py", file=sys.stderr)
        if guard["unsafe"]:
            return 2
    if tool_error:
        return 2
    return 1 if res["findings"] else 0
