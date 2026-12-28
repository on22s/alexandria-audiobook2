"""Schemathesis route check helper: the command line that run.sh and serve.sh start, and a facade.

The code lives in the hitogami_* modules beside this file. Each imports only those above it:
  hitogami_routes          rule tables (EXCLUDED_ROUTES and the rest), route scan, changed routes, schema filter
  hitogami_triage          report.md and summary.json from what a run left behind
  hitogami_fixtures        self-test inputs for the scan and the triage
  hitogami_guard_checks    self-test of guard/apifuzz_guard.py
  hitogami_sandbox_checks  self-test of sandbox.py, run.sh and serve.sh
  hitogami_cli             the subcommands (its docstring is the usage text) and the self-test they start

The names below are for callers that import this file. To replace one in a test,
patch it in the hitogami_* module that uses it: a patch here changes nothing there.
"""

from __future__ import annotations

import pathlib
import sys

_HERE = str(pathlib.Path(__file__).resolve().parent)
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)  # python -I leaves the script's folder out
_saved, sys.dont_write_bytecode = sys.dont_write_bytecode, True  # never leave a __pycache__ in the checkout

from hitogami_cli import USAGE_EXIT, _main_exit_code, main, selftest
from hitogami_fixtures import run_killed_st_selftest
from hitogami_guard_checks import run_guard_selftest
from hitogami_routes import (
    CHANGED_IGNORE_PREFIXES,
    EXCLUDED_ROUTES,  # to exclude a route by hand, add it to the table in hitogami_routes.py
    GUARD,
    GUARD_DIR,
    HTTP_METHODS,
    PATH_WORD_EXCEPTIONS,
    PATH_WORDS,
    RISKY_CALLS,
    SAFE_GETS,
    SANDBOX,
    SCAN_SKIP_DIRS,
    AppIndex,
    build_risky_calls,
    filter_schema,
    git_changed_lines,
    normalize_path,
    parse_changed_lines,
    plan_changed,
    scan_app,
    scan_source,
    select_changed,
)
from hitogami_sandbox_checks import run_sandbox_selftest
from hitogami_triage import (
    CONTRACT_CHECK,
    DELIBERATE_5XX,
    EVENT_MAX,
    FIELD_MAX,
    GROUPS_MAX,
    LINE_MAX,
    NOISE_CHECKS,
    PER_OPERATION_PHASES,
    RECORDS_MAX,
    SERVER_ERROR_CHECK,
    Events,
    GuardRecords,
    LogLines,
    check_run_complete,
    curl_for,
    guard_records,
    is_deliberate_5xx,
    read_diagnostics,
    render_report,
    run_triage,
    too_large,
    triage,
    triage_guard,
)

sys.dont_write_bytecode = _saved

__all__ = (
    "CHANGED_IGNORE_PREFIXES", "CONTRACT_CHECK", "DELIBERATE_5XX", "EVENT_MAX", "EXCLUDED_ROUTES", "FIELD_MAX",
    "GROUPS_MAX", "GUARD", "GUARD_DIR", "HTTP_METHODS", "LINE_MAX", "NOISE_CHECKS", "PATH_WORDS",
    "PATH_WORD_EXCEPTIONS", "PER_OPERATION_PHASES", "RECORDS_MAX", "RISKY_CALLS", "SAFE_GETS", "SANDBOX",
    "SCAN_SKIP_DIRS", "SERVER_ERROR_CHECK", "USAGE_EXIT", "AppIndex", "Events", "GuardRecords", "LogLines",
    "build_risky_calls", "check_run_complete", "curl_for", "filter_schema", "git_changed_lines", "guard_records",
    "is_deliberate_5xx", "main", "normalize_path", "parse_changed_lines", "plan_changed", "read_diagnostics",
    "render_report", "run_guard_selftest", "run_killed_st_selftest", "run_sandbox_selftest", "run_triage", "scan_app",
    "scan_source", "select_changed", "selftest", "too_large", "triage", "triage_guard",
)

if __name__ == "__main__":
    sys.exit(_main_exit_code(sys.argv[1:]))
