"""Self-test inputs for the scan and the triage: fake routers, Schemathesis event streams, and the triage runs
on files built from them."""

from __future__ import annotations

import base64
import json
import pathlib
import subprocess  # nosec B404 - runs our own interpreter on our own scripts
import sys
import time

from hitogami_routes import SANDBOX
from hitogami_triage import (
    EVENT_MAX,
    FIELD_MAX,
    GROUPS_MAX,
    LINE_MAX,
    RECORDS_MAX,
    Events,
    LogLines,
    guard_records,
    run_triage,
    triage,
    triage_guard,
)

# ---------------------------------------------------------------- selftest

_SELFTEST_ROUTER = '''
from fastapi import APIRouter
from core import check_global_gpu_lock
import helpers
from helpers import fetch_manifest as fm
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

@router.get("/api/lora/models")
async def lora_models():
    return helpers.load_manifest()

@router.get("/api/lora/imported")
async def lora_imported():
    return fm()

@router.get("/api/files/{name:path}")
async def get_file(name: str):
    return name

@router.api_route("/api/any")
async def any_route():
    return 1

@router.get("/api/config")
async def get_config():
    return 1

@router.post("/api/config")
async def set_config():
    check_global_gpu_lock("x")

def task():
    return 1

@router.get("/api/export/plain")
async def export_plain():
    return 1

@router.get("/api/documented")
async def documented():
    """Never calls subprocess or check_global_gpu_lock; a launcher does."""
    # a comment that names subprocess.Popen and hf_hub_download
    return 1

@router.get("/api/generate_script/bracket_roles")
async def bracket_roles():
    return []

@router.get("/api/generate_script/status")
async def generate_status():
    return []

@router.get("/api/plain")
async def plain():
    def task():
        return check_global_gpu_lock("nested")
    return 1
'''
_SELFTEST_HELPERS = '''
import hub

def load_manifest():
    return hub.download()

def fetch_manifest():
    return hub.download()
'''
_SELFTEST_HUB = '''
from huggingface_hub import hf_hub_download

def download():
    return hf_hub_download("repo", "file")
'''


_FAKE_ST = '''
import json, sys, time
lines = [{"Initialize": {}}, {"LoadingFinished": {"statistic": {"operations": {"total": 3, "selected": 3}}}},
         {"EngineStarted": {}}, {"PhaseStarted": {"phase": {"name": "fuzzing", "is_enabled": True}}},
         {"ScenarioStarted": {}}, {"ScenarioFinished": {"phase": "fuzzing", "recorder": {}}}, {"ScenarioStarted": {}}]
with open(sys.argv[1], "w") as fh:
    for ev in lines:
        fh.write(json.dumps(ev) + "\\n")
    fh.flush()
    time.sleep(60)
    fh.write(json.dumps({"EngineFinished": {"stop_reason": "completed"}}) + "\\n")
'''


def run_killed_st_selftest(tmp: pathlib.Path) -> tuple[int, str]:
    """Start a stand-in for `st` that writes part of its event stream, SIGKILL it partway, and triage the result."""
    tmp.mkdir()
    (tmp / "fake_st.py").write_text(_FAKE_ST, encoding="utf-8")
    nd = tmp / "events.ndjson"
    proc = subprocess.Popen([sys.executable, str(tmp / "fake_st.py"), str(nd)])  # nosec B603 - our own script
    try:
        deadline = time.monotonic() + 30
        while time.monotonic() < deadline and (not nd.exists() or nd.read_text().count("\n") < 7):
            time.sleep(0.05)
    finally:
        proc.kill()
        proc.wait(10)
    st_rc = str(128 - proc.returncode if proc.returncode < 0 else proc.returncode)  # bash's 137 for SIGKILL
    rc = run_triage(nd, tmp / "none.log", tmp / "out", {}, st_rc=st_rc, kept=3)
    return rc, (tmp / "out" / "report.md").read_text(encoding="utf-8")


def _case(cid, method, path, checks, status, body, sent=True, response=True):
    inter = {
        "request": {"method": method, "uri": f"http://127.0.0.1:1{path}", "headers": {}},
        "response": {"status_code": status, "content": {"$base64": base64.b64encode(body).decode()}} if response else None,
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


def _run(*scenarios, selected=1, phases=(), engine=True, stop="completed"):
    """A Schemathesis event stream around scenarios: plan, phases, and (unless engine=False) EngineFinished."""
    out = [{"Initialize": {}}, {"LoadingFinished": {"statistic": {"operations": {"total": selected, "selected": selected}}}},
           {"EngineStarted": {}}]
    out += [{"PhaseStarted": {"phase": {"name": ph, "is_enabled": True}}} for ph in phases]
    for sc in scenarios:
        out += [{"ScenarioStarted": {}}, sc]
    if engine:
        out.append({"EngineFinished": {"stop_reason": stop}})
    return out


# Scan fixtures shaped like the two routes score2 H1 found: a method called on an
# instance the handler (or a helper) builds or imports.
_SELFTEST_METHODS = {
    "routers.m": '''
from fastapi import APIRouter
import takes
from state import manager
from history import History, Child
from widgets import Widget
import cbmod
import functools
router = APIRouter()

@router.post("/api/m/snapshot")
async def snapshot():
    return takes.capture(1)

@router.post("/api/m/cancel")
async def cancel():
    manager.update_fields(1)

@router.post("/api/m/direct")
async def direct():
    return History(1).capture()

@router.post("/api/m/inherit")
async def inherit():
    return Child(1).base_work()

@router.post("/api/m/annotated")
async def annotated():
    return takes.annotated(None)

@router.post("/api/m/attr")
async def attr():
    return takes.Owner().go()

@router.post("/api/m/callback")
async def callback():
    return functools.partial(cbmod.worker)

@router.post("/api/m/ctor")
async def ctor():
    return Widget()

@router.post("/api/m/unknown")
async def unknown(thing):
    return thing.capture()

@router.post("/api/m/safe_method")
async def safe_method():
    return History(1).safe()
''',
    "takes": '''
from history import History
import history
def capture(root):
    h = History(root)
    return h.capture()
def annotated(h: "history.History"):
    return h.capture()
class Owner:
    def __init__(self):
        self.h = History(0)
    def go(self):
        return self.h.capture()
''',
    "history": '''
import decoder
class Base:
    def base_work(self):
        return decoder.decode()
class History(Base):
    def __init__(self, root):
        self.root = root
    def capture(self):
        return self._decode()
    def _decode(self):
        return decoder.decode()
    def safe(self):
        return 1
class Child(History):
    pass
''',
    "decoder": '''
from media import run_check
def decode():
    return run_check(["ffmpeg"])
''',
    "media": '''
import subprocess
def run_check(cmd):
    return subprocess.Popen(cmd)
''',
    "state": '''
from project import Manager
manager = Manager("/data")
''',
    "project": '''
import decoder
class Manager:
    def __init__(self, root):
        self.root = root
    def update_fields(self, n):
        return decoder.decode()
''',
    "cbmod": '''
import media
def worker():
    return media.run_check(["x"])
''',
    "widgets": '''
import media
class Widget:
    def __init__(self):
        media.run_check(["x"])
''',
}


def _triage_rc(p: pathlib.Path, name: str, ndjson: pathlib.Path, server_log: str = "none.log",
               guard: str | None = None) -> tuple[int, str]:
    """run_triage's exit code on files in P, and its report's text ("" when none was written)."""
    rc = run_triage(ndjson, p / server_log, p / name, {}, guard_log=p / guard if guard else None)
    rep = p / name / "report.md"
    return rc, rep.read_text(encoding="utf-8") if rep.exists() else ""


def _longest_str(obj) -> int:
    """The length of the longest string anywhere in OBJ (dicts, lists, sets and tuples walked; keys included)."""
    if isinstance(obj, str):
        return len(obj)
    if isinstance(obj, dict):
        return max((max(_longest_str(k), _longest_str(v)) for k, v in obj.items()), default=0)
    if isinstance(obj, (list, tuple, set)):
        return max((_longest_str(v) for v in obj), default=0)
    return 0


def _streaming_triage_selftest(check, clean: pathlib.Path, p: pathlib.Path) -> None:
    """score6 M1: the triage streams what the sandbox wrote and stops at its record and group caps, so a file of
    tiny records cannot multiply into memory. CLEAN is a complete ndjson the triage passes (exit 0)."""
    inst = json.dumps({"kind": "installed"}) + "\n"
    (p / "g_ok.jsonl").write_text(inst + "{}\n" * (RECORDS_MAX - 1), encoding="utf-8")
    check(_triage_rc(p, "o_gok", clean, guard="g_ok.jsonl")[0] == 0,
          "triage: a guard log of exactly RECORDS_MAX records is read whole (control)")
    (p / "g_dense.jsonl").write_text(inst + "{}\n" * RECORDS_MAX, encoding="utf-8")
    rc, rep = _triage_rc(p, "o_gdense", clean, guard="g_dense.jsonl")
    check(rc == 2 and f"holds more than {RECORDS_MAX} records" in rep,
          f"triage: a guard log of more than RECORDS_MAX records is a tool error, reading stops (rc {rc})")
    (p / "g_groups.jsonl").write_text(inst + "".join(json.dumps({"kind": "k", "detail": f"d{i}"}) + "\n"
                                                     for i in range(GROUPS_MAX + 1)), encoding="utf-8")
    rc, rep = _triage_rc(p, "o_ggroups", clean, guard="g_groups.jsonl")
    check(rc == 2 and f"{GROUPS_MAX} distinct groups" in rep,
          f"triage: a guard log of more than GROUPS_MAX distinct groups is a tool error (rc {rc})")
    # score7 L4 (N3): a grouped field is kept to FIELD_MAX characters, which is what bounds a group's memory
    # (GROUPS_MAX groups of fields up to LINE_MAX each would otherwise hold gigabytes).
    wide = "w" * (FIELD_MAX * 20)
    (p / "g_wide.jsonl").write_text(
        inst + json.dumps({"kind": wide, "detail": wide, "phase": wide}) + "\n"
        + json.dumps({"refused": True, "kind": wide, "detail": wide, "route": "/" + wide, "stack": [wide] * 3}) + "\n",
        encoding="utf-8")
    g_wide = triage_guard(guard_records(p / "g_wide.jsonl"), [])
    check(len(g_wide["allowed"]) == 1 and len(g_wide["unsafe"]) == 1 and _longest_str(g_wide) == FIELD_MAX,
          f"triage: guard fields far over FIELD_MAX are kept to exactly FIELD_MAX characters ({_longest_str(g_wide)})")
    (p / "d_wide.log").write_text(
        'ERROR:AlexandriaDiagnostics:' + json.dumps({"operation": wide, "error_type": wide, "status_code": 500,
                                                       "traceback": [{"file": wide, "line": 1, "function": wide}]})
        + "\n", encoding="utf-8")
    lines_w = LogLines(p / "d_wide.log", keep=lambda ln: "AlexandriaDiagnostics:" in ln)
    groups_w = triage(Events(clean), lines_w, [], None, None)["server_error_groups"]
    check(len(groups_w) == 1 and _longest_str(groups_w) == FIELD_MAX,
          f"triage: diagnostics fields far over FIELD_MAX are kept to exactly FIELD_MAX characters "
          f"({_longest_str(groups_w)})")
    # score7 N1 (N6): a guard line over LINE_MAX is not read, and the run is incomplete (it could be a refusal).
    (p / "g_long.jsonl").write_text(inst + json.dumps({"kind": "k", "detail": "x" * LINE_MAX}) + "\n" + inst,
                                    encoding="utf-8")
    rc, rep = _triage_rc(p, "o_glong", clean, guard="g_long.jsonl")
    check(rc == 2 and f"1 guard log lines over {LINE_MAX} bytes were not read" in rep,
          f"triage: a guard line over LINE_MAX is not read and the run is incomplete (score7 N1; rc {rc})")
    (p / "g_long.jsonl").unlink()
    with open(p / "g_big.jsonl", "wb") as fh:  # score6 L3 (K1): the guard log is size-checked like the rest
        fh.write(inst.encode())
        fh.truncate(SANDBOX.FILE_MAX + 1)
    rc, rep = _triage_rc(p, "o_gbig", clean, guard="g_big.jsonl")
    check(rc == 2 and not (p / "o_gbig").exists(),
          f"triage: a guard log over FILE_MAX is a tool error, and is not read (rc {rc})")
    diag = 'ERROR:AlexandriaDiagnostics:{"operation": "%s", "error_type": "E", "status_code": 500}\n'
    (p / "d_ok.log").write_text((diag % "x") * RECORDS_MAX, encoding="utf-8")
    rc, rep = _triage_rc(p, "o_dok", clean, server_log="d_ok.log")
    check(rc == 1 and "stopped reading" not in rep,
          f"triage: exactly RECORDS_MAX diagnostics are read whole and reported (control; rc {rc})")
    (p / "d_dense.log").write_text((diag % "x") * (RECORDS_MAX + 1), encoding="utf-8")
    rc, rep = _triage_rc(p, "o_ddense", clean, server_log="d_dense.log")
    check(rc == 2 and f"more than {RECORDS_MAX} AlexandriaDiagnostics" in rep,
          f"triage: more than RECORDS_MAX diagnostics is a tool error, reading stops (rc {rc})")
    (p / "d_groups.log").write_text("".join(diag % f"op{i}" for i in range(GROUPS_MAX + 2)), encoding="utf-8")
    rc, rep = _triage_rc(p, "o_dgroups", clean, server_log="d_groups.log")
    check(rc == 2 and f"{GROUPS_MAX} distinct groups" in rep,
          f"triage: more than GROUPS_MAX distinct diagnostics groups is a tool error (rc {rc})")
    good = clean.read_text(encoding="utf-8")
    (p / "e_long.ndjson").write_bytes(good.encode() + b'{"x": "' + b"y" * EVENT_MAX + b'"}\n')
    rc, rep = _triage_rc(p, "o_elong", p / "e_long.ndjson")
    check(rc == 2 and f"over {EVENT_MAX} bytes were not read" in rep,
          f"triage: a Schemathesis event over EVENT_MAX is not read and the run is incomplete (rc {rc})")
    (p / "e_long.ndjson").unlink()
    (p / "e_bad.ndjson").write_text(good + "[1]\n{not json\n", encoding="utf-8")
    rc, rep = _triage_rc(p, "o_ebad", p / "e_bad.ndjson")
    check(rc == 2 and "2 Schemathesis ndjson lines are not JSON objects" in rep,
          f"triage: ndjson lines that are not JSON objects make the run incomplete (rc {rc})")
    # Peak memory, measured: dense files of tiny records (score6 M1: a 31 MiB guard log took the old triage to
    # 1,568 MiB). The wrapper's only child is the triage, so its children's peak RSS is the triage's.
    (p / "g_dense16.jsonl").write_bytes(inst.encode() + b"{}\n" * ((16 << 20) // 3))
    (p / "d_dense16.log").write_bytes(b'AlexandriaDiagnostics:{"status_code":500}\n' * ((16 << 20) // 42))
    peak = subprocess.run(  # nosec B603 - our own interpreter and api_fuzz.py
        [sys.executable, "-I", "-B", "-c", "import resource, subprocess, sys; subprocess.run(sys.argv[1:], "
         "stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL); "
         "print(resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss >> 10)",
         sys.executable, "-I", "-B", str(pathlib.Path(__file__).resolve().with_name("api_fuzz.py")), "triage", str(clean),
         str(p / "d_dense16.log"), str(p / "o_peak"), "--guard", str(p / "g_dense16.jsonl")],
        capture_output=True, text=True, timeout=120, check=False)
    try:
        mib = int(peak.stdout.strip().splitlines()[-1])
    except (ValueError, IndexError):
        mib = -1
    check(0 < mib < 200, f"triage: peak memory on 16 MiB dense guard and server logs stays under 200 MiB ({mib} MiB)")
