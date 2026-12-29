#!/usr/bin/env bash
# Self-test for tools/mutation_changed.sh, run entirely in throwaway Git repositories.
#
# Each repository has app/pkg/calc.py (a module in a subfolder, which
# tools/mutation_check.sh refuses), an unchanged app/pkg/other.py, and
# app/tests/test_calc.py. Against the base, the head changes line 2 (checked
# exactly) and adds unchecked() (line 10, run but never checked) and table()
# (a dict whose second item, line 16, is never checked). Line 6 is UNCHANGED
# and run but never checked, so a tool that lost its diff filter reports it.
#
# The test asserts:
#   * both tools report survivors on lines 10 and 16 only (not 6, not 2, and
#     fermut's dict-item drop keyed on 16, not on 15 where its span starts),
#     with exact executed counts, Cosmic Ray SKIPPED rows not counted as
#     executed, and no abnormal worker (the enum-case trap);
#   * the checkout is byte-identical afterwards (every file, .git included), and
#     an untracked app/.env never reaches the scratch tree;
#   * the default scratch goes under /var/tmp even when TMPDIR is set;
#   * refusals: a report or tmp path inside the checkout, a tests/ module, no
#     changed lines;
#   * a reused report directory loses the files of an earlier run;
#   * AA2_MUTATION_TOOLS=cosmic-ray with AA2_MUTATION_CR_WORKERS=2 gives the
#     serial counts although a test fails whenever another test run is active
#     (a load-dependent flake): the kills are rerun one at a time after the
#     workers stop, survivors are never rerun, and every flip is listed with
#     the failing test. The tests ran in the workers' copies (module copies
#     private, the rest hard links on tmpfs, without any of the scratch's
#     runtime files: two locks the baseline created in a dot folder that a
#     ".*" rule git-ignores, as AA2's .task_ownership is; none of the four
#     inherited runtime variables is set), each worker had its own TMPDIR,
#     workers listen on 127.0.0.1 and are waited for, the estimate divides by
#     the workers, the skipped tool and an unchanged named module are WARNINGs
#     (exit 3), and no worker survives;
#   * AA2_MUTATION_CR_MAX_SECS stops Cosmic Ray, in the first pass and in the
#     kill recheck, reports executed of planned and exits 3; a run where
#     Cosmic Ray finds no mutant warns and exits 3;
#   * a serial run reruns a timeout kill with a fresh baseline;
#   * with stub tools: a Cosmic Ray crash keeps its log, its message and
#     fermut's finished results, in the first pass and in the recheck; a
#     tool that leaves the module edited is fatal; SIGTERM reaches every
#     process in the tool's group, and one that ignores TERM gets KILL; a
#     worker that dies at start is named;
#   * SIGINT during a real fermut run stops its group and removes the scratch;
#   * the report writer's unit tests (app/tests/test_mutation_changed_report.py)
#     pass against this copy of the writer, when that file is beside tools/.
#
# Needs the tool venv (tools/mutation_changed.sh --setup) or
# AA2_MUTATION_TOOLS_PYTHON; skips (exit 0) when it is absent. The throwaway
# tests import nothing from the app, so the tool interpreter runs them too.
set -euo pipefail
for _git_env in ${!GIT_@}; do
    unset "$_git_env"
done
unset _git_env

HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
fail() { echo "selftest: FAIL: $*" >&2; exit 1; }
note() { echo "selftest: $*"; }

PY=${AA2_MUTATION_TOOLS_PYTHON:-/var/tmp/aa2-mutation-venv/bin/python}
if [ ! -x "$PY" ] || [ ! -x "$(dirname "$PY")/fermut" ] || [ ! -x "$(dirname "$PY")/cosmic-ray" ]; then
    echo "selftest: SKIP: no fermut/cosmic-ray beside '$PY'; run tools/mutation_changed.sh --setup" >&2
    exit 0
fi
export AA2_MUTATION_TOOLS_PYTHON=$PY AA2_MUTATION_TEST_PYTHON=$PY AA2_MUTATION_JOBS=2
unset AA2_MUTATION_TOOLS AA2_MUTATION_CR_WORKERS AA2_MUTATION_CR_MAX_SECS AA2_MUTATION_TMP AA2_MUTATION_REPORT_DIR \
    AA2_MUTATION_KEEP SELFTEST_MARK_DIR SELFTEST_SLOW SELFTEST_LOAD_FLAKE SELFTEST_RECHECK_SLOW \
    SELFTEST_TIMEOUT_ONCE SELFTEST_STATE_LOCK SELFTEST_SLOW_SECOND_BASELINE SELFTEST_FAIL_SECOND_BASELINE SELFTEST_FAIL_IN_WORKER STUB_FERMUT STUB_CR_EXEC STUB_SLOW_WORKER STUB_DEAD_WORKER

# Exact counts of the control run (fermut 0.9.3, cosmic-ray 8.9.0).
FERMUT_EXECUTED=${SELFTEST_FERMUT_EXECUTED:-24}
CR_EXECUTED=${SELFTEST_CR_EXECUTED:-39}

T=$(mktemp -d "${AA2_SELFTEST_TMP:-/var/tmp}/aa2-mutchanged-selftest.XXXXXX")
# A small tmpfs dir for the parallel run: tmpfs has no reflink, so the
# workers' hard-link copies are exercised. Falls back to $T.
shm_parent=${AA2_SELFTEST_SHM_DIR:-/dev/shm}
SHM=$(mktemp -d "$shm_parent/aa2-mutchanged-selftest.XXXXXX" 2>/dev/null || mktemp -d "$T/shm.XXXXXX")
if [ "${AA2_SELFTEST_KEEP:-0}" = 1 ]; then
    trap 'echo "selftest: kept $T $SHM"' EXIT
else
    trap 'rm -rf "$T" "$SHM"' EXIT
fi

# --- 0. The report writer's unit tests, against THIS copy of the writer. ---
unit=$HERE/../app/tests/test_mutation_changed_report.py
if [ -f "$unit" ]; then
    (cd "$HERE/../app" && AA2_MUTATION_REPORT_PY=$HERE/mutation_changed_report.py "$PY" -m unittest -q \
        tests.test_mutation_changed_report > "$T/unit.log" 2>&1) || {
        cat "$T/unit.log" >&2; fail "report writer unit tests failed"; }
    note "report writer unit tests pass"
else
    note "no app/tests/test_mutation_changed_report.py beside tools/; unit tests not run"
fi

g() { git -c core.hooksPath=/dev/null -c commit.gpgsign=false -c user.name=t -c user.email=t@localhost "$@"; }

make_repo() {
    local r=$1
    mkdir -p "$r/tools" "$r/app/pkg" "$r/app/tests"
    cp "$HERE/mutation_changed.sh" "$HERE/mutation_changed_report.py" "$HERE/mutation_copy_common.sh" "$r/tools/"
    : > "$r/app/tests/__init__.py"
    printf '.*\n!.gitignore\n' > "$r/.gitignore"   # AA2's rule: dot folders such as .task_ownership are ignored
    printf 'def checked(x):\n    return x\n\n\ndef noise(x):\n    return x * 7\n' > "$r/app/pkg/calc.py"
    printf 'def other(x):\n    return x - 1\n' > "$r/app/pkg/other.py"
    cat > "$r/app/tests/test_calc.py" <<'EOF'
import hashlib
import json
import os
import tempfile
import time
import unittest

from pkg import calc

_RUNTIME_ENV_VARS = (
    "ALEXANDRIA_DATA_DIR",
    "ALEXANDRIA_RUNTIME_ROOT",
    "ALEXANDRIA_MANUAL_LLM_DATA_DIR",
    "ALEXANDRIA_REVIEW_CANCEL_FILE",
)

# Scratch runs (not in a worker): the first one is the baseline, so its
# module is the head; any other module version there is a recheck mutant.


def _hash():
    with open(calc.__file__, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


def _is_mutant(d):
    head = os.path.join(d, "head")
    if not os.path.exists(head):
        with open(head, "w") as f:
            f.write(_hash())
        return False
    with open(head) as f:
        return f.read() != _hash()


def _alive(pid):
    try:
        os.kill(pid, 0)
    except OSError:
        return False
    return True


def _mark():
    path = os.path.abspath(calc.__file__)
    in_worker = "/worker" in path
    d = os.environ.get("SELFTEST_MARK_DIR")
    if d:
        with open(os.path.join(d, str(os.getpid())), "w") as f:
            f.write(path)
        with open(os.path.join(d, f"tmp.{os.getpid()}"), "w") as f:
            f.write(tempfile.gettempdir())
        seen_env = {name: os.environ[name] for name in _RUNTIME_ENV_VARS if name in os.environ}
        with open(os.path.join(d, f"env.{os.getpid()}"), "w") as f:
            json.dump(seen_env, f)
    if os.environ.get("SELFTEST_STATE_LOCK"):
        # Runtime state as the app keeps it: task locks in a dot folder (git-
        # ignored by the repo's ".*" rule, as AA2's .task_ownership is) under
        # ALEXANDRIA_DATA_DIR, else under the copy's root. None of the four
        # inherited runtime-path variables may stay set inside a test.
        import fcntl
        set_vars = [name for name in _RUNTIME_ENV_VARS if name in os.environ]
        if set_vars:
            raise AssertionError(f"inherited runtime env vars stayed set: {', '.join(set_vars)}")
        root = os.environ.get("ALEXANDRIA_DATA_DIR") or os.path.dirname(os.path.dirname(os.path.dirname(path)))
        state = os.path.join(root, ".selftest_state")
        os.makedirs(state, exist_ok=True)
        if d:
            with open(os.path.join(d, f"state.{os.getpid()}"), "w") as f:
                f.write(state)
        with open(os.path.join(state, "a.lock"), "a+b") as a, open(os.path.join(state, "b.lock"), "a+b") as b:
            for lock in (a, b):
                try:
                    fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
                except OSError:
                    raise AssertionError("state lock busy: another worker holds this copy's lock")
            time.sleep(0.3)
    load = os.environ.get("SELFTEST_LOAD_FLAKE")
    if load and not in_worker and not os.path.exists(os.path.join(load, "head")):
        time.sleep(2)   # a measurable first baseline, so the estimate is not 0
    if load:
        # Mutants with an odd hash are immune to the flake, so their first
        # result is real: one rerun after the first pass means a survivor was
        # rerun, and it fails here.
        odd = int(_hash()[-1], 16) % 2 == 1
        if not in_worker:
            if _is_mutant(load) and odd:
                raise AssertionError("recheck trap: a mutant immune to the load flake ran again")
        elif not odd:
            me = f"active.{os.getpid()}"
            open(os.path.join(load, me), "w").close()
            try:
                time.sleep(0.4)
                others = [n for n in os.listdir(load)
                          if n.startswith("active.") and n != me and _alive(int(n.split(".")[1]))]
            finally:
                os.remove(os.path.join(load, me))
            if others:
                raise AssertionError("simulated load flake: another test run was active")
    slow = os.environ.get("SELFTEST_RECHECK_SLOW")
    if slow and not in_worker and _is_mutant(slow):
        with open(os.path.join(slow, f"sleeper.{os.getpid()}"), "w") as f:
            f.write(str(os.getpid()))
        time.sleep(60)
    once = os.environ.get("SELFTEST_TIMEOUT_ONCE")
    if once and not in_worker:
        first = not os.path.exists(os.path.join(once, "head"))
        if _is_mutant(once):
            if not os.path.exists(os.path.join(once, "slept")):
                open(os.path.join(once, "slept"), "w").close()
                time.sleep(50)   # past the first pass's timeout, once
        elif first:
            time.sleep(6)   # a slow first baseline: the recheck must measure its own
    slow2 = os.environ.get("SELFTEST_SLOW_SECOND_BASELINE")
    if slow2 and not in_worker:
        first = not os.path.exists(os.path.join(slow2, "head"))
        if not _is_mutant(slow2) and not first:
            time.sleep(45)   # the baseline before the recheck spends the cap
    fail2 = os.environ.get("SELFTEST_FAIL_SECOND_BASELINE")
    if fail2 and not in_worker:
        first = not os.path.exists(os.path.join(fail2, "head"))
        if not _is_mutant(fail2) and not first:
            raise AssertionError("simulated failure of the baseline before the recheck")
    if os.environ.get("SELFTEST_FAIL_IN_WORKER") and in_worker:
        time.sleep(1)
        raise AssertionError("simulated kill in a worker")
    if os.environ.get("SELFTEST_SLOW"):
        time.sleep(float(os.environ["SELFTEST_SLOW"]))


class CalcTests(unittest.TestCase):
    def test_checked(self):
        _mark()
        self.assertEqual(calc.checked(5), 6)
        self.assertEqual(calc.checked(0), 1)

    def test_runs_unchecked(self):
        calc.noise(2)
        calc.unchecked(2)

    def test_table_first_item(self):
        self.assertEqual(calc.table(1)["a"], 1)
EOF
    g -C "$r" init -q
    g -C "$r" add -A
    g -C "$r" commit -q -m base
    cat > "$r/app/pkg/calc.py" <<'EOF'
def checked(x):
    return x + 1


def noise(x):
    return x * 7


def unchecked(x):
    return x * 3


def table(x):
    return {
        "a": x,
        "b": x + 2,
    }
EOF
    g -C "$r" commit -q -am head
    echo "SECRET=never-copied" > "$r/app/.env"   # untracked
}

snapshot() {
    (cd "$1" && find . -type f -print0 | LC_ALL=C sort -z | xargs -0 sha256sum)
}

# merged_lines <report.txt>: the merged survivor list's "file:line" keys.
merged_lines() {
    sed -n '/^== Survivors merged by line ==/,/^lines with survivors/p' "$1" | grep -o '^app/[^ ]*' | tr '\n' ' '
}

# groups_gone <stderr>: every process group the wrapper printed has exited.
groups_gone() {
    local pg
    for pg in $(sed -n 's/.*process group \([0-9]*\) (.*/\1/p' "$1"); do
        if kill -0 -- "-$pg" 2>/dev/null; then
            kill -KILL -- "-$pg" 2>/dev/null || true
            return 1
        fi
    done
    return 0
}

# A spec-loaded tool needs its cached dependency inside fermut's private
# HOME. A missing dependency skips the test and leaves a false survivor.
R_PATHS=$T/repo_paths
make_repo "$R_PATHS"
mkdir -p "$R_PATHS/tools/vale" "$T/cache/aa2-vale"
touch "$T/cache/aa2-vale/wheel"
cat > "$R_PATHS/tools/vale/check.py" <<'EOF'
import os
from pathlib import Path

def get_vale_home():
    cache = os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache")
    return Path(os.environ.get("AA2_VALE_HOME", Path(cache) / "aa2-vale"))
EOF
cat > "$R_PATHS/app/tests/test_paths.py" <<'EOF'
import importlib.util
import unittest
from pathlib import Path
import root_target
from pkg import other

repo = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location("vale_unslop_check", repo / "tools/vale/check.py")
tool = importlib.util.module_from_spec(spec)
spec.loader.exec_module(tool)

class PathTests(unittest.TestCase):
    def test_root_and_app(self):
        self.assertIs(root_target.checked(), True)
        self.assertIs(other.checked(), True)

    @unittest.skipUnless((tool.get_vale_home() / "wheel").is_file(), "missing wheel")
    def test_tool(self):
        self.assertIs(tool.checked(), True)
EOF
targets=(root_target.py app/pkg/other.py tools/vale/check.py)
for rel in "${targets[@]}"; do
    printf '\ndef checked():\n    return False\n' >> "$R_PATHS/$rel"
done
g -C "$R_PATHS" add -A
g -C "$R_PATHS" commit -qm "path fixtures"
for rel in "${targets[@]}"; do
    sed -i 's/return False/return True/' "$R_PATHS/$rel"
done
check_path_mutants() {
    local rc=0
    env -u AA2_VALE_HOME XDG_CACHE_HOME="$T/cache" AA2_MUTATION_TMP="$T/tmp_paths" \
        AA2_MUTATION_REPORT_DIR="$T/rep_paths" "$R_PATHS/tools/mutation_changed.sh" HEAD "$@" test_paths \
        > "$T/paths.out" 2> "$T/paths.err" || rc=$?
    [ "$rc" = 0 ] || { cat "$T/paths.err" >&2; fail "path run $* exited $rc"; }
    "$PY" - "$T/rep_paths/survivors.json" "$#" <<'EOF' || fail "missed mutants in $*"
import json, sys
report = json.load(open(sys.argv[1]))
for tool, per_file in (("fermut", 2), ("cosmic_ray", 1)):
    stats = report[tool]
    assert stats["executed"] == stats["killed"] == per_file * int(sys.argv[2]), (tool, stats)
EOF
}
check_path_mutants tools/vale/check.py
check_path_mutants root_target.py
check_path_mutants ./root_target.py pkg/other tools/vale/check.py
note "root, spec-loaded Vale, and mixed targets: both tools killed the changed returns"

# A root file and an app file can share a name. A bare name keeps the app
# file, ./ selects the root file, and the report names each by its repo path.
printf 'def root_only():\n    return False\n' > "$R_PATHS/twin.py"
printf '\n\ndef app_only():\n    return False\n' > "$R_PATHS/app/twin.py"
cat > "$R_PATHS/app/tests/test_twin.py" <<'EOF'
import importlib.util
import unittest
from pathlib import Path

import twin as app_twin

spec = importlib.util.spec_from_file_location("root_twin", Path(__file__).resolve().parents[2] / "twin.py")
root_twin = importlib.util.module_from_spec(spec)
spec.loader.exec_module(root_twin)


class TwinTests(unittest.TestCase):
    def test_runs_unchecked(self):
        app_twin.app_only()
        root_twin.root_only()
EOF
g -C "$R_PATHS" add -A
g -C "$R_PATHS" commit -qm "twin fixtures"
sed -i 's/return False/return True/' "$R_PATHS/twin.py" "$R_PATHS/app/twin.py"
# check_twin <argument> <the one module the report must name>
check_twin() {
    local rc=0
    AA2_MUTATION_TMP="$T/tmp_paths" AA2_MUTATION_REPORT_DIR="$T/rep_twin" \
        "$R_PATHS/tools/mutation_changed.sh" HEAD "$1" test_twin > "$T/twin.out" 2> "$T/twin.err" || rc=$?
    [ "$rc" = 0 ] || { cat "$T/twin.err" >&2; fail "twin run $1 exited $rc"; }
    grep -qx "modules:    $2" "$T/rep_twin/report.txt" || fail "twin run $1: the report does not name $2"
    "$PY" - "$T/rep_twin/survivors.json" "$2" <<'EOF' || fail "twin run $1: survivors are not all in $2"
import json, sys
report = json.load(open(sys.argv[1]))
for tool in ("fermut", "cosmic_ray"):
    files = {s["file"] for s in report[tool]["survivors"]}
    assert files == {sys.argv[2]}, (tool, files)
EOF
}
check_twin twin.py app/twin.py
check_twin ./twin.py twin.py
check_twin app/twin.py app/twin.py
# Root files get the same refusals as app/ and tools/ files.
ln -s root_target.py "$R_PATHS/root_link.py"
echo 'x = 1' > "$R_PATHS/root_untracked.py"
for bad in root_link.py ./root_link.py root_untracked.py ./root_untracked.py; do
    rc=0
    AA2_MUTATION_TMP="$T/tmp_paths" "$R_PATHS/tools/mutation_changed.sh" HEAD "$bad" test_paths > /dev/null 2>&1 || rc=$?
    [ "$rc" = 2 ] || fail "refusal for root '$bad': exit $rc, want 2"
done
rm "$R_PATHS/root_link.py" "$R_PATHS/root_untracked.py"
note "same-named root and app files: a bare name keeps app/, ./ selects the root, the report names each path; root symlinks and untracked root files are refused"

# --- 1. Normal run: both tools, serial. ---
R=$T/repo1
make_repo "$R"
before=$(snapshot "$R")
mkdir -p "$T/ramlike" "$T/rep1"
# A reused report directory: an earlier parallel run's files must not survive.
for stale in cosmic_ray_first_kills.json cosmic-ray-recheck.toml cosmic_ray_recheck.log run_tests.sh; do
    echo stale > "$T/rep1/$stale"
done
rc=0
TMPDIR=$T/ramlike AA2_MUTATION_TMP=$T/tmp1 AA2_MUTATION_REPORT_DIR=$T/rep1 AA2_MUTATION_KEEP=1 \
    "$R/tools/mutation_changed.sh" HEAD~1 app/pkg/calc.py test_calc > "$T/run1.out" 2> "$T/run1.err" || rc=$?
[ "$rc" = 0 ] || { cat "$T/run1.err" >&2; fail "normal run exited $rc, want 0"; }
[ "$(snapshot "$R")" = "$before" ] || fail "the checkout changed during the run"
scratch=$(find "$T/tmp1" -maxdepth 1 -name 'aa2-mutation-changed.*' -type d | head -n 1)
[ -n "$scratch" ] || fail "AA2_MUTATION_KEEP=1 kept no scratch"
[ ! -e "$scratch/repo/app/.env" ] || fail "untracked app/.env reached the scratch"
cmp -s "$R/app/pkg/calc.py" "$scratch/repo/app/pkg/calc.py" || fail "scratch module is not the head version"
rm -rf "$scratch"
[ -z "$(ls -A "$T/ramlike")" ] || fail "the run wrote into TMPDIR"
for stale in cosmic_ray_first_kills.json cosmic-ray-recheck.toml cosmic_ray_recheck.log; do
    [ ! -e "$T/rep1/$stale" ] || fail "a stale $stale from an earlier run stayed in the reused report dir"
done
grep -q '2>&1' "$T/rep1/run_tests.sh" || fail "the kept test command does not capture stderr"
got=$(merged_lines "$T/rep1/report.txt")
[ "$got" = "app/pkg/calc.py:10 app/pkg/calc.py:16 " ] || fail "merged survivor lines '$got', want lines 10 and 16"
grep -q '^app/pkg/calc.py:10 | [^-].* | [^-]' "$T/rep1/report.txt" || fail "line 10 is not a survivor of both tools"
grep -q '^app/pkg/calc.py:16 | .*dict-item-drop.* | [^-]' "$T/rep1/report.txt" || \
    fail "line 16 lacks fermut's dict-item drop or a Cosmic Ray survivor"
grep -q 'survival .* of executed' "$T/rep1/report.txt" || fail "report lacks the executed-only rate"
! grep -q '^WARNING' "$T/rep1/report.txt" || fail "a clean run printed a WARNING"
"$PY" - "$T/rep1/survivors.json" "$FERMUT_EXECUTED" "$CR_EXECUTED" > "$T/counts1" <<'EOF' || fail "count check failed; report: $T/rep1/report.txt"
import json, sys
d = json.load(open(sys.argv[1]))
f, c = d["fermut"], d["cosmic_ray"]
for tool, part in (("fermut", f), ("cosmic_ray", c)):
    lines = {s["file"] for s in part["survivors"]}
    assert lines == {"app/pkg/calc.py"}, (tool, lines)
assert f["executed"] == f["killed"] + f["survived"] + f["timed_out"] + f["errored"], f
assert c["executed"] == c["killed"] + c["survived"] + c.get("incompetent", 0), c
assert c["skipped"] > 0, "the git filter skipped nothing: line 6 must be skipped"
assert not [k for k in c if k.startswith("worker_")], ("abnormal workers", c)
assert c.get("pending", 0) == 0 and c["planned"] == c["executed"], c
assert f["survived"] > 0 and c["survived"] > 0
for want, got in ((sys.argv[2], f["executed"]), (sys.argv[3], c["executed"])):
    assert not want or int(want) == got, ("executed", want, got)
print(f["executed"], c["executed"], c["killed"], c["survived"])
EOF
read -r f_exec cr_exec cr_killed cr_surv < "$T/counts1"
note "normal run: lines 10 and 16 survive in both tools; fermut executed $f_exec, Cosmic Ray $cr_exec; checkout unchanged"

# --- 2. Refusals, each before any scratch is created; L2 default scratch. ---
R=$T/repo2
make_repo "$R"
before=$(snapshot "$R")
rc=0; AA2_MUTATION_TMP=$T/tmp2 AA2_MUTATION_REPORT_DIR=$R/rep \
    "$R/tools/mutation_changed.sh" HEAD~1 app/pkg/calc.py test_calc > /dev/null 2>&1 || rc=$?
[ "$rc" = 2 ] || fail "report dir inside the checkout: exit $rc, want 2"
rc=0; AA2_MUTATION_TMP=$R/tmp "$R/tools/mutation_changed.sh" HEAD~1 app/pkg/calc.py test_calc > /dev/null 2>&1 || rc=$?
[ "$rc" = 2 ] || fail "tmp inside the checkout: exit $rc, want 2"
rc=0; AA2_MUTATION_TMP=$T/tmp2 "$R/tools/mutation_changed.sh" HEAD~1 app/tests/__init__.py test_calc > /dev/null 2>&1 || rc=$?
[ "$rc" = 2 ] || fail "a tests/ file as the module: exit $rc, want 2"
rc=0; AA2_MUTATION_TOOLS=all AA2_MUTATION_TMP=$T/tmp2 "$R/tools/mutation_changed.sh" HEAD~1 app/pkg/calc.py test_calc > /dev/null 2>&1 || rc=$?
[ "$rc" = 2 ] || fail "AA2_MUTATION_TOOLS=all: exit $rc, want 2"
[ "$(snapshot "$R")" = "$before" ] || fail "a refused run changed the checkout"
[ ! -e "$T/tmp2" ] || [ -z "$(ls -A "$T/tmp2")" ] || fail "a refused run left scratch behind"
mkdir -p "$T/ramlike2"
rc=0; TMPDIR=$T/ramlike2 AA2_MUTATION_REPORT_DIR=$T/rep2 \
    "$R/tools/mutation_changed.sh" HEAD app/pkg/calc.py test_calc > /dev/null 2> "$T/run2.err" || rc=$?
[ "$rc" = 1 ] || fail "no changed lines: exit $rc, want 1"
grep -q 'scratch: /var/tmp/aa2-mutation-changed\.' "$T/run2.err" || \
    { cat "$T/run2.err" >&2; fail "default scratch is not under /var/tmp"; }
[ -z "$(ls -A "$T/ramlike2")" ] || fail "the default scratch went to TMPDIR"
leftover=$(sed -n 's/.*scratch: \(.*\)$/\1/p' "$T/run2.err")
[ ! -e "$leftover" ] || fail "the no-changes refusal left scratch behind: $leftover"
note "refusals: report/tmp inside the checkout, tests/ module, bad tool name, no changed lines; scratch under /var/tmp"

# --- Stub tools for sections 3 and 6. ---
REAL_BIN=$(dirname "$PY")
S=$T/stubbin
mkdir -p "$S"
cat > "$S/python" <<EOF
#!/usr/bin/env bash
# Worker start: STUB_DEAD_WORKER=N makes worker N die, STUB_SLOW_WORKER=S delays each.
case "\$*" in
    *web.run_app*)
        case "\${TMPDIR:-}" in
            */worker\${STUB_DEAD_WORKER:-none}/tmp) echo "stub: this worker dies at start" >&2; exit 1 ;;
        esac
        sleep "\${STUB_SLOW_WORKER:-0}" ;;
esac
exec $(printf %q "$PY") "\$@"
EOF
printf '#!/usr/bin/env bash\nexec %q "$@"\n' "$REAL_BIN/cr-filter-git" > "$S/cr-filter-git"
cat > "$S/fermut" <<EOF
#!/usr/bin/env bash
case "\${STUB_FERMUT:-}:\${1:-}" in
    *:--version|:*) exec $(printf %q "$REAL_BIN/fermut") "\$@" ;;
    tamper:*) echo "# tampered" >> app/pkg/calc.py; exit 0 ;;
    hang:*)
        bash -c 'trap "echo got-term > \$STUB_MARK; exit 0" TERM; while :; do sleep 0.1; done' &
        wait ;;
    hang-noterm:*)
        bash -c 'trap "" TERM; echo \$\$ > \$STUB_MARK; while :; do sleep 0.1; done' &
        wait ;;
esac
EOF
cat > "$S/cosmic-ray" <<EOF
#!/usr/bin/env bash
if [ "\${1:-}" = exec ]; then
    case "\${STUB_CR_EXEC:-}" in
        crash) echo "simulated cosmic-ray crash" >&2; exit 3 ;;
        crash2:*)
            # Crash on the second exec: the kill recheck.
            if [ -e "\${STUB_CR_EXEC#crash2:}" ]; then echo "simulated recheck crash" >&2; exit 4; fi
            : > "\${STUB_CR_EXEC#crash2:}" ;;
    esac
fi
exec $(printf %q "$REAL_BIN/cosmic-ray") "\$@"
EOF
chmod +x "$S"/*

# --- 3. Parallel Cosmic Ray, fermut skipped, one unchanged named module. ---
R=$T/repo3
make_repo "$R"
before=$(snapshot "$R")
mkdir -p "$T/mark3" "$T/flaky3" "$T/shared3"
rc=0
# The stub python starts each worker 3 s late: exec must wait for them. All
# four inherited runtime-path variables (pointing into the shared folder)
# must be unset before any test runs.
ALEXANDRIA_DATA_DIR=$T/shared3/data ALEXANDRIA_RUNTIME_ROOT=$T/shared3/runtime \
    ALEXANDRIA_MANUAL_LLM_DATA_DIR=$T/shared3/manual_llm ALEXANDRIA_REVIEW_CANCEL_FILE=$T/shared3/review.cancel \
    SELFTEST_STATE_LOCK=1 SELFTEST_LOAD_FLAKE=$T/flaky3 SELFTEST_MARK_DIR=$T/mark3 AA2_MUTATION_TOOLS=cosmic-ray AA2_MUTATION_CR_WORKERS=2 AA2_MUTATION_KEEP=1 \
    AA2_MUTATION_TOOLS_PYTHON=$S/python STUB_SLOW_WORKER=3 AA2_MUTATION_TMP=$SHM/tmp3 AA2_MUTATION_REPORT_DIR=$T/rep3 \
    "$R/tools/mutation_changed.sh" HEAD~1 app/pkg/calc.py app/pkg/other.py test_calc > "$T/run3.out" 2> "$T/run3.err" || rc=$?
[ "$rc" = 3 ] || { cat "$T/run3.err" >&2; fail "parallel run exited $rc, want 3 (fermut skipped)"; }
[ "$(snapshot "$R")" = "$before" ] || fail "the checkout changed during the parallel run"
groups_gone "$T/run3.err" || fail "a Cosmic Ray worker group survived the run"
scratch=$(find "$SHM/tmp3" -maxdepth 1 -name 'aa2-mutation-changed.*' -type d | head -n 1)
[ -n "$scratch" ] || fail "AA2_MUTATION_KEEP=1 kept no parallel scratch"
for w in worker1 worker2; do
    # Cosmic Ray rewrites the module in place: a shared inode would leak
    # one worker's mutant into the other copies.
    [ "$(stat -c %i "$scratch/$w/app/pkg/calc.py")" != "$(stat -c %i "$scratch/repo/app/pkg/calc.py")" ] || \
        fail "$w shares the mutated module's inode with the scratch"
    cmp -s "$scratch/$w/app/pkg/calc.py" "$R/app/pkg/calc.py" || fail "$w's module is not the head version"
done
shm_fs=$(stat -f -c %T "$SHM" 2>/dev/null || echo unknown)
if [ "$shm_fs" = tmpfs ]; then
    [ "$(stat -c %i "$scratch/worker1/app/tests/test_calc.py")" = "$(stat -c %i "$scratch/repo/app/tests/test_calc.py")" ] || \
        fail "on tmpfs the worker copy should be hard links"
else
    note "hard-link copy path was not tested: $SHM is not tmpfs (filesystem: $shm_fs)"
fi
# Every runtime file the scratch's baseline made, git-ignored ones included,
# is the copy's own in each worker: no shared inode, not just for the first.
[ -z "$(find "$T/shared3" -mindepth 1 -print -quit)" ] || \
    fail "tests wrote into an inherited runtime-path variable under $T/shared3"
env_seen=0
for f in "$T/mark3"/env.*; do
    [ -e "$f" ] || continue
    env_seen=$((env_seen + 1))
    [ "$(cat "$f")" = "{}" ] || fail "inherited runtime env var stayed set inside a test: $(cat "$f")"
done
[ "$env_seen" -gt 0 ] || fail "no env.* records were written by the stub test"
for lock in a.lock b.lock; do
    [ -f "$scratch/repo/.selftest_state/$lock" ] || fail "the scratch's baseline made no .selftest_state/$lock"
    git -C "$scratch/repo" check-ignore -q ".selftest_state/$lock" || \
        fail ".selftest_state/$lock is not git-ignored in the scratch, unlike AA2's .task_ownership"
    for w in worker1 worker2; do
        if [ -e "$scratch/$w/.selftest_state/$lock" ] && \
            [ "$(stat -c %i "$scratch/$w/.selftest_state/$lock")" = "$(stat -c %i "$scratch/repo/.selftest_state/$lock")" ]; then
            fail "$w shares the scratch's ignored .selftest_state/$lock (same inode)"
        fi
    done
done
for f in "$T/mark3"/state.*; do
    case "$(cat "$f")" in
        */aa2-mutation-changed.*/repo/.selftest_state|*/aa2-mutation-changed.*/worker[12]/.selftest_state) ;;
        *) fail "a test kept its locks in $(cat "$f"), not under its own copy's root" ;;
    esac
done
rm -rf "$scratch"
grep -q '^WARNING: fermut skipped: AA2_MUTATION_TOOLS=cosmic-ray' "$T/rep3/report.txt" || fail "no WARNING for the skipped tool"
grep -q '^WARNING: app/pkg/other.py has no added or changed lines' "$T/rep3/report.txt" || \
    fail "no WARNING for the unchanged named module"
grep -q "^executed $cr_exec of $cr_exec planned  killed $cr_killed .* survived $cr_surv " "$T/rep3/report.txt" || \
    fail "parallel counts differ from the serial run ($cr_exec executed, $cr_killed killed, $cr_surv survived)"
got=$(merged_lines "$T/rep3/report.txt")
[ "$got" = "app/pkg/calc.py:10 app/pkg/calc.py:16 " ] || fail "parallel survivor lines '$got'"
grep -q 'cosmic_ray_workers=2' "$T/rep3/report.txt" || fail "report does not record the workers"
# Tests failed whenever another test run was active: only rerunning each
# kill on its own brings the counts back to the serial ones.
rechecked=$(sed -n 's/.*cosmic_ray_kills_rechecked=\([0-9]*\).*/\1/p' "$T/rep3/report.txt")
flips=$(sed -n 's/^kill recheck .* flipped to survived \([0-9]*\) .*/\1/p' "$T/rep3/report.txt")
[ -n "$rechecked" ] && [ -n "$flips" ] && [ "$flips" -gt 0 ] && [ "$flips" = $((rechecked - cr_killed)) ] || \
    fail "kill recheck: rechecked '$rechecked', flipped '$flips', want flipped = rechecked - $cr_killed > 0"
listed=$(grep -c '^FLIPPED app/pkg/calc.py:[0-9]* \[core/[A-Za-z_]* #[0-9]*\] first run: FAIL: test_checked (tests.test_calc.CalcTests[^)]*): AssertionError: simulated load flake' \
    "$T/rep3/report.txt" || true)
[ "$listed" = "$flips" ] || fail "the report lists $listed flipped mutants with their failing test, want $flips"
grep -q "^kill recheck (every kill of the parallel pass), one mutant at a time after the first pass: rechecked $rechecked, confirmed $cr_killed, flipped to survived $flips" \
    "$T/rep3/report.txt" || fail "no kill recheck summary"
[ "$(grep -c '^mutation_changed: flipped on the kill recheck: ' "$T/run3.err")" = "$flips" ] || fail "the flips are not on stderr"
[ -s "$T/rep3/cosmic_ray_first_kills.json" ] || fail "the first-pass kills were not kept"
# Hard-linked worker copies must not share the scratch's runtime state.
! grep -q 'state lock busy' "$T/rep3/cosmic_ray_first_kills.json" || \
    fail "workers shared the scratch's lock file: a test in one worker blocked a test in another"
est=$(grep -o "estimate [1-9][0-9]*s ($cr_exec x [0-9.]*s baseline / 2 worker(s))" "$T/run3.err") || fail "no non-zero 2-worker estimate"
"$PY" - "$est" "$cr_exec" <<'EOF' || fail "the estimate does not divide by the workers: $est"
import re, sys
e, b = re.match(r"estimate (\d+)s \(\d+ x ([\d.]+)s", sys.argv[1]).groups()
assert int(e) == round(int(sys.argv[2]) * float(b) / 2), (e, b)
EOF
for f in "$T/mark3"/tmp.*; do
    ran=$(cat "$T/mark3/${f##*/tmp.}")
    case "$ran" in
        */worker1/*) want=worker1/tmp ;;
        */worker2/*) want=worker2/tmp ;;
        *) continue ;;
    esac
    case "$(cat "$f")" in
        */$want) ;;
        *) fail "a test in ${want%/tmp} ran with TMPDIR $(cat "$f")" ;;
    esac
done
for w in 1 2; do
    grep -q '^======== Running on http://127\.0\.0\.1:[0-9]* ========$' "$T/rep3/cosmic_ray_worker$w.log" || \
        fail "worker $w did not listen on 127.0.0.1 only"
done
ran_in=$(awk 1 "$T/mark3"/[0-9]* | sed 's#.*/aa2-mutation-changed\.[^/]*/##' | sort | uniq -c | awk '{print $2"="$1}' | tr '\n' ' ')
case "$ran_in" in
    *repo/app/pkg/calc.py=*worker1/app/pkg/calc.py=*worker2/app/pkg/calc.py=*) ;;
    *) fail "tests did not run in the scratch and both worker copies: $ran_in" ;;
esac
note "parallel: 2 workers match the serial counts after $flips of $rechecked load-flaked kills flipped on the one-at-a-time recheck, each listed; tests ran in the workers' copies with their own TMPDIR and their own ignored locks, with all four runtime env vars unset; WARNINGs, exit 3"

# --- 3b. The cap falls inside the kill recheck. ---
R=$T/repo3b
make_repo "$R"
mkdir -p "$T/slow3b"
rc=0
SELFTEST_RECHECK_SLOW=$T/slow3b AA2_MUTATION_TOOLS=cosmic-ray AA2_MUTATION_CR_WORKERS=2 AA2_MUTATION_CR_MAX_SECS=40 \
    AA2_MUTATION_TMP=$T/tmp3b AA2_MUTATION_REPORT_DIR=$T/rep3b \
    timeout -s TERM 180 "$R/tools/mutation_changed.sh" HEAD~1 app/pkg/calc.py test_calc > /dev/null 2> "$T/run3b.err" || rc=$?
[ "$rc" = 3 ] || { tail -n 20 "$T/run3b.err" >&2; fail "cap during the recheck: exit $rc, want 3"; }
grep -q '^WARNING: Cosmic Ray incomplete: stopped at the AA2_MUTATION_CR_MAX_SECS cap of 40s during the kill recheck' "$T/rep3b/report.txt" || \
    fail "no WARNING for the cap during the kill recheck"
grep -q '^WARNING: Cosmic Ray: [0-9]* first-pass kills were not rerun by the recheck' "$T/rep3b/report.txt" || \
    fail "kills left unrechecked at the cap are not warned"
groups_gone "$T/run3b.err" || fail "a group survived the cap in the recheck"
cr_spent=$(sed -n 's/.* cosmic_ray=\([0-9]*\)s .*/\1/p' "$T/rep3b/report.txt")
[ -n "$cr_spent" ] && [ "$cr_spent" -le 45 ] || fail "Cosmic Ray ran ${cr_spent}s against a 40 s cap: the recheck got more than was left"
# Cosmic Ray ran the slow test in its own session; it must end with Cosmic Ray.
sleep 1
for f in "$T/slow3b"/sleeper.*; do
    [ -e "$f" ] || fail "no recheck mutant reached the slow test"
    if kill -0 "$(cat "$f")" 2>/dev/null; then
        kill -KILL "$(cat "$f")"
        fail "the test Cosmic Ray was running at the cap outlived it"
    fi
done
[ -z "$(ls -A "$T/tmp3b")" ] || fail "the cap in the recheck left scratch behind"
note "cap inside the kill recheck: stopped, unrechecked kills warned, exit 3"

# --- 3c. Serial: a timeout kill is rerun with a fresh baseline. ---
R=$T/repo3c
make_repo "$R"
mkdir -p "$T/once3c"
rc=0
SELFTEST_TIMEOUT_ONCE=$T/once3c AA2_MUTATION_TOOLS=cosmic-ray AA2_MUTATION_TMP=$T/tmp3c AA2_MUTATION_REPORT_DIR=$T/rep3c \
    "$R/tools/mutation_changed.sh" HEAD~1 app/pkg/calc.py test_calc > /dev/null 2> "$T/run3c.err" || rc=$?
[ "$rc" = 3 ] || { tail -n 20 "$T/run3c.err" >&2; fail "serial timeout recheck: exit $rc, want 3 (fermut skipped)"; }
[ -e "$T/once3c/slept" ] || fail "no mutant ran into the timeout"
grep -q "^executed $cr_exec of $cr_exec planned  killed $cr_killed (of which by timeout 0)  survived $cr_surv " "$T/rep3c/report.txt" || \
    fail "a timeout kill caused by a slow run was kept (want $cr_killed killed, 0 by timeout, $cr_surv survived)"
grep -q '^kill recheck (every timeout kill of the serial pass), one mutant at a time after the first pass: rechecked 1,' "$T/rep3c/report.txt" || \
    fail "no recheck of the timeout kill"
# The first baseline took about 6 s (timeout about 36 s); the one measured
# before the recheck was fast, so the recheck uses the 30 s minimum.
grep -q '^timeout = 3[6-9]\.' "$T/rep3c/cosmic-ray.toml" || fail "the first pass's timeout is not from the slow baseline"
grep -q '^timeout = 30.0$' "$T/rep3c/cosmic-ray-recheck.toml" || fail "the recheck's timeout is not from a fresh baseline"
grep -q 'cosmic_ray_recheck_timeout=30.0s' "$T/rep3c/report.txt" || fail "the recheck timeout is not recorded"
note "serial: a load-length timeout kill is rerun with a fresh baseline and timeout; counts match"

# --- 3d. The baseline before the recheck fails. ---
R=$T/repo3d
make_repo "$R"
mkdir -p "$T/fail3d"
rc=0
SELFTEST_FAIL_SECOND_BASELINE=$T/fail3d AA2_MUTATION_TOOLS=cosmic-ray AA2_MUTATION_CR_WORKERS=2 \
    AA2_MUTATION_TMP=$T/tmp3d AA2_MUTATION_REPORT_DIR=$T/rep3d \
    "$R/tools/mutation_changed.sh" HEAD~1 app/pkg/calc.py test_calc > /dev/null 2> "$T/run3d.err" || rc=$?
[ "$rc" = 1 ] || { tail -n 20 "$T/run3d.err" >&2; fail "failed recheck baseline: exit $rc, want 1"; }
grep -q '^WARNING: Cosmic Ray failed: the unittest baseline before the kill recheck failed; [0-9]* kills were not rechecked' \
    "$T/rep3d/report.txt" || fail "no WARNING for the failed recheck baseline"
grep -q 'simulated failure of the baseline before the recheck' "$T/rep3d/recheck_baseline_unittest.log" || \
    fail "recheck_baseline_unittest.log was not kept"
grep -q 'simulated failure of the baseline before the recheck' "$T/run3d.err" || fail "the baseline failure is not on stderr"
note "recheck baseline fails: exit 1, WARNING, log kept"

# --- 3e. The baseline before the recheck spends the cap. ---
R=$T/repo3e
make_repo "$R"
mkdir -p "$T/slow3e"
rc=0
SELFTEST_SLOW_SECOND_BASELINE=$T/slow3e AA2_MUTATION_TOOLS=cosmic-ray AA2_MUTATION_CR_WORKERS=2 AA2_MUTATION_CR_MAX_SECS=30 \
    AA2_MUTATION_TMP=$T/tmp3e AA2_MUTATION_REPORT_DIR=$T/rep3e \
    "$R/tools/mutation_changed.sh" HEAD~1 app/pkg/calc.py test_calc > /dev/null 2> "$T/run3e.err" || rc=$?
[ "$rc" = 3 ] || { tail -n 20 "$T/run3e.err" >&2; fail "cap spent before the recheck: exit $rc, want 3"; }
grep -q '^WARNING: Cosmic Ray incomplete: the AA2_MUTATION_CR_MAX_SECS cap of 30s was spent before the kill recheck; [1-9][0-9]* kills were not rechecked and may be false' \
    "$T/rep3e/report.txt" || fail "no WARNING that the cap was spent before the recheck"
[ ! -e "$T/rep3e/cosmic_ray_recheck.log" ] || fail "a recheck started with the cap already spent"
note "cap spent before the recheck: no recheck, WARNING, exit 3"

# --- 4. Wall-clock cap. ---
R=$T/repo4
make_repo "$R"
rc=0
SELFTEST_SLOW=1 AA2_MUTATION_TOOLS=cosmic-ray AA2_MUTATION_CR_MAX_SECS=4 \
    AA2_MUTATION_TMP=$T/tmp4 AA2_MUTATION_REPORT_DIR=$T/rep4 \
    "$R/tools/mutation_changed.sh" HEAD~1 app/pkg/calc.py test_calc > "$T/run4.out" 2> "$T/run4.err" || rc=$?
[ "$rc" = 3 ] || { cat "$T/run4.err" >&2; fail "capped run exited $rc, want 3"; }
grep -q "Cosmic Ray: $cr_exec mutants to run; estimate [0-9]*s ($cr_exec x " "$T/run4.err" || fail "no estimate before exec"
grep -q '^WARNING: Cosmic Ray incomplete: stopped at the AA2_MUTATION_CR_MAX_SECS cap of 4s' "$T/rep4/report.txt" || \
    fail "no WARNING for the cap"
done_n=$(sed -n "s/^executed \([0-9]*\) of $cr_exec planned .*/\1/p" "$T/rep4/report.txt")
[ -n "$done_n" ] && [ "$done_n" -lt "$cr_exec" ] || fail "capped run: executed '$done_n' of $cr_exec planned"
groups_gone "$T/run4.err" || fail "the capped Cosmic Ray group survived"
[ -z "$(ls -A "$T/tmp4")" ] || fail "the capped run left scratch behind"
note "cap: stopped at 4 s with $done_n of $cr_exec executed, WARNING, exit 3"

# --- 4b. The cap stops a parallel first pass: its kills are unrechecked. ---
R=$T/repo4b
make_repo "$R"
rc=0
SELFTEST_FAIL_IN_WORKER=1 AA2_MUTATION_TOOLS=cosmic-ray AA2_MUTATION_CR_WORKERS=2 AA2_MUTATION_CR_MAX_SECS=8 \
    AA2_MUTATION_TMP=$T/tmp4b AA2_MUTATION_REPORT_DIR=$T/rep4b \
    "$R/tools/mutation_changed.sh" HEAD~1 app/pkg/calc.py test_calc > /dev/null 2> "$T/run4b.err" || rc=$?
[ "$rc" = 3 ] || { tail -n 20 "$T/run4b.err" >&2; fail "capped parallel run exited $rc, want 3"; }
grep -q '^WARNING: Cosmic Ray incomplete: stopped at the AA2_MUTATION_CR_MAX_SECS cap of 8s; its [1-9][0-9]* kills were not rechecked and may be false' \
    "$T/rep4b/report.txt" || fail "a capped parallel pass does not say its kills were not rechecked"
groups_gone "$T/run4b.err" || fail "a group survived the capped parallel run"
note "cap in a parallel first pass: WARNING says the kills were not rechecked"

# --- 5. Cosmic Ray finds nothing to mutate. ---
R=$T/repo5
make_repo "$R"
printf 'def other(x):\n    return x - 1\n\n\nNAME = "other"\n' > "$R/app/pkg/other.py"
g -C "$R" commit -q -am "a line with nothing to mutate"
rc=0
AA2_MUTATION_TOOLS=cosmic-ray AA2_MUTATION_TMP=$T/tmp5 AA2_MUTATION_REPORT_DIR=$T/rep5 \
    "$R/tools/mutation_changed.sh" HEAD~1 app/pkg/other.py test_calc > /dev/null 2> "$T/run5.err" || rc=$?
[ "$rc" = 3 ] || { cat "$T/run5.err" >&2; fail "zero-mutant run exited $rc, want 3"; }
grep -q '^WARNING: Cosmic Ray executed no mutants' "$T/rep5/report.txt" || fail "no WARNING when Cosmic Ray ran nothing"
note "zero mutants: WARNING, exit 3"

# --- 6. Stub tools (made before section 3). ---

# 6a. Cosmic Ray crashes after fermut finished.
R=$T/repo6
make_repo "$R"
rc=0
STUB_CR_EXEC=crash AA2_MUTATION_TOOLS_PYTHON=$S/python AA2_MUTATION_TMP=$T/tmp6 AA2_MUTATION_REPORT_DIR=$T/rep6 \
    "$R/tools/mutation_changed.sh" HEAD~1 app/pkg/calc.py test_calc > /dev/null 2> "$T/run6.err" || rc=$?
[ "$rc" = 1 ] || { cat "$T/run6.err" >&2; fail "Cosmic Ray crash: exit $rc, want 1"; }
grep -q 'simulated cosmic-ray crash' "$T/run6.err" || fail "the crash message did not reach stderr"
grep -q 'simulated cosmic-ray crash' "$T/rep6/cosmic_ray_exec.log" || fail "cosmic_ray_exec.log was not kept"
[ -s "$T/rep6/fermut.log" ] || fail "fermut.log was not kept"
grep -q '^WARNING: Cosmic Ray failed: cosmic-ray exec exit 3' "$T/rep6/report.txt" || fail "report lacks the crash WARNING"
grep -q "^executed $f_exec  killed" "$T/rep6/report.txt" || fail "fermut's finished results were lost"
kept=$(sed -n 's/.*see the WARNING lines in \(.*\)$/\1/p' "$T/run6.err")
[ -n "$kept" ] && [ -f "$kept" ] || fail "the failure message names no existing file: '$kept'"
[ -z "$(ls -A "$T/tmp6")" ] || fail "the crash left scratch behind"
note "Cosmic Ray crash: exit 1, message shown, logs and fermut's results kept"

# 6b. A tool leaves the module edited.
R=$T/repo7
make_repo "$R"
rc=0
STUB_FERMUT=tamper AA2_MUTATION_TOOLS=fermut AA2_MUTATION_TOOLS_PYTHON=$S/python \
    AA2_MUTATION_TMP=$T/tmp7 AA2_MUTATION_REPORT_DIR=$T/rep7 \
    "$R/tools/mutation_changed.sh" HEAD~1 app/pkg/calc.py test_calc > /dev/null 2> "$T/run7.err" || rc=$?
[ "$rc" = 1 ] || fail "tampering tool: exit $rc, want 1"
grep -q "fermut left a named module changed in the scratch; log kept at $T/rep7/fermut.log" "$T/run7.err" || \
    { cat "$T/run7.err" >&2; fail "the integrity check did not fire"; }
[ -f "$T/rep7/fermut.log" ] || fail "the named log does not exist"
note "integrity: a module left edited is fatal, log kept"

# 6c. SIGTERM reaches every process in the tool's group.
R=$T/repo8
make_repo "$R"
mkdir -p "$T/tmp8"
set -m
STUB_FERMUT=hang STUB_MARK=$T/term8 AA2_MUTATION_TOOLS=fermut AA2_MUTATION_TOOLS_PYTHON=$S/python \
    AA2_MUTATION_TMP=$T/tmp8 AA2_MUTATION_REPORT_DIR=$T/rep8 \
    "$R/tools/mutation_changed.sh" HEAD~1 app/pkg/calc.py test_calc > /dev/null 2> "$T/run8.err" &
wpid=$!
set +m
end=$((SECONDS + 120))
until grep -q 'process group .*fermut.log' "$T/run8.err" 2>/dev/null || ! kill -0 "$wpid" 2>/dev/null || [ $SECONDS -ge $end ]; do
    sleep 0.2
done
sleep 1   # let the stub start its child
kill -TERM "$wpid"
rc=0; wait "$wpid" || rc=$?
[ "$rc" = 143 ] || fail "SIGTERM: wrapper exit $rc, want 143"
groups_gone "$T/run8.err" || fail "the tool's group survived SIGTERM"
[ "$(cat "$T/term8" 2>/dev/null)" = got-term ] || fail "a process in the tool's group never got SIGTERM"
[ -z "$(ls -A "$T/tmp8")" ] || fail "SIGTERM left scratch behind"
note "SIGTERM: the whole group got TERM, scratch removed"

# 6d. A process that ignores TERM gets KILL.
R=$T/repo8b
make_repo "$R"
mkdir -p "$T/tmp8b"
set -m
STUB_FERMUT=hang-noterm STUB_MARK=$T/pid8b AA2_MUTATION_TOOLS=fermut AA2_MUTATION_TOOLS_PYTHON=$S/python \
    AA2_MUTATION_TMP=$T/tmp8b AA2_MUTATION_REPORT_DIR=$T/rep8b \
    "$R/tools/mutation_changed.sh" HEAD~1 app/pkg/calc.py test_calc > /dev/null 2> "$T/run8b.err" &
wpid=$!
set +m
end=$((SECONDS + 120))
until [ -s "$T/pid8b" ] || ! kill -0 "$wpid" 2>/dev/null || [ $SECONDS -ge $end ]; do
    sleep 0.2
done
[ -s "$T/pid8b" ] || fail "the TERM-ignoring stub never started"
stubborn=$(cat "$T/pid8b")
kill -TERM "$wpid"
rc=0; wait "$wpid" || rc=$?
sleep 0.5
[ "$rc" = 143 ] || fail "SIGTERM with a TERM-ignoring child: wrapper exit $rc, want 143"
if kill -0 "$stubborn" 2>/dev/null; then
    kill -KILL "$stubborn"
    fail "a process that ignores TERM survived: kill_group sent no KILL"
fi
groups_gone "$T/run8b.err" || fail "the TERM-ignoring group survived"
note "SIGTERM: a process that ignores TERM got KILL"

# 6e. The kill recheck's exec crashes.
R=$T/repo6e
make_repo "$R"
rc=0
STUB_CR_EXEC=crash2:$T/exec6e AA2_MUTATION_TOOLS=cosmic-ray AA2_MUTATION_CR_WORKERS=2 AA2_MUTATION_TOOLS_PYTHON=$S/python \
    AA2_MUTATION_TMP=$T/tmp6e AA2_MUTATION_REPORT_DIR=$T/rep6e \
    "$R/tools/mutation_changed.sh" HEAD~1 app/pkg/calc.py test_calc > /dev/null 2> "$T/run6e.err" || rc=$?
[ "$rc" = 1 ] || { tail -n 20 "$T/run6e.err" >&2; fail "recheck crash: exit $rc, want 1"; }
grep -q 'simulated recheck crash' "$T/run6e.err" || fail "the recheck crash message did not reach stderr"
grep -q 'simulated recheck crash' "$T/rep6e/cosmic_ray_recheck.log" || fail "cosmic_ray_recheck.log was not kept"
grep -q '^WARNING: Cosmic Ray failed: cosmic-ray exec (kill recheck) exit 4' "$T/rep6e/report.txt" || \
    fail "report lacks the recheck crash WARNING"
groups_gone "$T/run6e.err" || fail "a group survived the recheck crash"
[ -z "$(ls -A "$T/tmp6e")" ] || fail "the recheck crash left scratch behind"
note "recheck crash: exit 1, message shown, log kept"

# 6f. A worker dies at start: the message names its log, without waiting
# out the 60 s listen deadline.
R=$T/repo6f
make_repo "$R"
rc=0
t6f=$SECONDS
STUB_DEAD_WORKER=2 AA2_MUTATION_TOOLS=cosmic-ray AA2_MUTATION_CR_WORKERS=2 AA2_MUTATION_TOOLS_PYTHON=$S/python \
    AA2_MUTATION_TMP=$T/tmp6f AA2_MUTATION_REPORT_DIR=$T/rep6f \
    "$R/tools/mutation_changed.sh" HEAD~1 app/pkg/calc.py test_calc > /dev/null 2> "$T/run6f.err" || rc=$?
[ "$rc" = 1 ] || { tail -n 20 "$T/run6f.err" >&2; fail "dead worker: exit $rc, want 1"; }
grep -q "Cosmic Ray worker 2 (port [0-9]*) exited or did not listen within 60s; log kept at $T/rep6f/cosmic_ray_worker2.log" "$T/run6f.err" || \
    { tail -n 5 "$T/run6f.err" >&2; fail "the message does not name worker 2's log"; }
grep -q 'stub: this worker dies at start' "$T/rep6f/cosmic_ray_worker2.log" || fail "worker 2's log was not kept"
[ $((SECONDS - t6f)) -lt 45 ] || fail "a dead worker was noticed only after $((SECONDS - t6f)) s"
groups_gone "$T/run6f.err" || fail "a worker group survived the start failure"
note "dead worker: named, its log kept"

# --- 7. SIGINT during a real fermut run. ---
R=$T/repo9
make_repo "$R"
mkdir -p "$T/tmp9"
# A background job of a non-interactive shell starts with SIGINT ignored, and
# bash cannot trap a signal ignored on entry; this self-test itself may run
# that way (nohup ... &). Start the wrapper with SIGINT back at its default,
# as from a terminal.
set -m
AA2_MUTATION_TMP=$T/tmp9 AA2_MUTATION_REPORT_DIR=$T/rep9 "$PY" -c '
import os, signal, sys
signal.signal(signal.SIGINT, signal.SIG_DFL)
os.execv(sys.argv[1], sys.argv[1:])
' "$R/tools/mutation_changed.sh" HEAD~1 app/pkg/calc.py test_calc > /dev/null 2> "$T/run9.err" &
wpid=$!
set +m
end=$((SECONDS + 120))
until grep -q 'process group .*fermut.log' "$T/run9.err" 2>/dev/null || ! kill -0 "$wpid" 2>/dev/null || [ $SECONDS -ge $end ]; do
    sleep 0.2
done
grep -q 'process group .*fermut.log' "$T/run9.err" || { cat "$T/run9.err" >&2; fail "the run never reached fermut"; }
kill -INT "$wpid"
rc=0; wait "$wpid" || rc=$?
[ "$rc" = 130 ] || fail "SIGINT: wrapper exit $rc, want 130"
groups_gone "$T/run9.err" || fail "fermut's group survived SIGINT"
[ -z "$(ls -A "$T/tmp9")" ] || fail "SIGINT left scratch behind: $(ls -A "$T/tmp9")"
note "SIGINT: fermut group stopped, scratch removed"

# --- 8. tools/*.py and tools/sub/*.py targets plus mixed app/+tools/ and refusals (#3568). ---
make_tools_repo() {
    local r=$1
    make_repo "$r"
    mkdir -p "$r/tools/sub" "$r/tools/listening_lab" "$r/.github/workflows"
    printf '.*\n!.gitignore\n!.github/\n!.github/**\n' > "$r/.gitignore"
    printf 'def checked(x):\n    return x\n\n\ndef noise(x):\n    return x * 7\n' > "$r/tools/helper.py"
    printf 'def nested(x):\n    return x\n' > "$r/tools/sub/nested.py"
    printf 'x = 1\n' > "$r/tools/note.sh"
    printf 'ignored = 1\n' > "$r/tools/listening_lab/ignored.py"
    printf 'name: sample\n' > "$r/.github/workflows/sample.yml"
    cat > "$r/app/tests/test_tools_helper.py" <<'EOF'
import os
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tools import helper
from tools.sub import nested


class ToolTests(unittest.TestCase):
    def test_checked(self):
        if "PYTEST_CURRENT_TEST" not in os.environ:
            self.assertEqual(os.path.basename(os.getcwd()), "app")
        wf = Path(__file__).resolve().parents[2] / ".github/workflows/sample.yml"
        self.assertTrue(wf.is_file(), f"missing {wf}")
        self.assertEqual(helper.checked(5), 6)
        self.assertEqual(helper.checked(0), 1)
        self.assertEqual(nested.nested(3), 4)

    def test_runs_unchecked(self):
        helper.noise(2)
        helper.unchecked(2)
EOF
    g -C "$r" add -A
    g -C "$r" commit -q -m "tools base"
    cat > "$r/tools/helper.py" <<'EOF'
def checked(x):
    return x + 1


def noise(x):
    return x * 7


def unchecked(x):
    return x * 3
EOF
    printf 'def nested(x):\n    return x + 1\n' > "$r/tools/sub/nested.py"
    printf 'x = 2\n' > "$r/tools/note.sh"
    printf 'ignored = 2\n' > "$r/tools/listening_lab/ignored.py"
    printf 'def extra(x):\n    return x + 1\n' > "$r/app/pkg/calc.py"
    g -C "$r" commit -q -am "tools head"
    echo "untracked = 1" > "$r/tools/untracked.py"
}

R=$T/repo_tools
make_tools_repo "$R"
before=$(snapshot "$R")
rc=0
AA2_MUTATION_TMP=$T/tmp_tools AA2_MUTATION_REPORT_DIR=$T/rep_tools \
    "$R/tools/mutation_changed.sh" HEAD~1 tools/helper.py tests.test_tools_helper > "$T/run_tools.out" 2> "$T/run_tools.err" || rc=$?
[ "$rc" = 0 ] || { cat "$T/run_tools.err" >&2; fail "tools/helper.py run exited $rc, want 0"; }
[ "$(snapshot "$R")" = "$before" ] || fail "tools/helper.py run changed the checkout"
grep -q '^modules:    tools/helper.py$' "$T/rep_tools/report.txt" || fail "report header does not list tools/helper.py"
! grep -q 'app/tools/' "$T/rep_tools/report.txt" || fail "report leaked app/tools/ prefix"
got=$(sed -n '/^== Survivors merged by line ==/,/^lines with survivors/p' "$T/rep_tools/report.txt" | grep -o '^tools/[^ ]*' | tr '\n' ' ')
[ "$got" = "tools/helper.py:10 " ] || fail "tools/helper.py merged survivor lines '$got', want 'tools/helper.py:10 '"
grep -q '^tools/helper.py:10 | [^-].* | [^-]' "$T/rep_tools/report.txt" || fail "tools/helper.py:10 not reported by both tools"
"$PY" - "$T/rep_tools/survivors.json" <<'EOF' || fail "tools/helper.py survivors.json check failed"
import json, sys
d = json.load(open(sys.argv[1]))
assert d["fermut"]["skipped_on_named_modules"], d["fermut"]
assert d["cosmic_ray"]["skipped"] > 0, d["cosmic_ray"]
assert {s["file"] for s in d["fermut"]["survivors"]} == {"tools/helper.py"}, d["fermut"]
assert {s["file"] for s in d["cosmic_ray"]["survivors"]} == {"tools/helper.py"}, d["cosmic_ray"]
EOF
note "tools/helper.py: both tools merged on tools/helper.py:10, no app/tools/ prefix, checkout unchanged"

rc=0
AA2_MUTATION_TMP=$T/tmp_tools_sub AA2_MUTATION_REPORT_DIR=$T/rep_tools_sub \
    "$R/tools/mutation_changed.sh" HEAD~1 tools/sub/nested.py tests.test_tools_helper > /dev/null 2> "$T/run_tools_sub.err" || rc=$?
[ "$rc" = 0 ] || { cat "$T/run_tools_sub.err" >&2; fail "tools/sub/nested.py run exited $rc, want 0"; }
grep -q '^modules:    tools/sub/nested.py$' "$T/rep_tools_sub/report.txt" || fail "report header does not list tools/sub/nested.py"
! grep -q 'app/tools/' "$T/rep_tools_sub/report.txt" || fail "nested tools report leaked app/tools/ prefix"
note "tools/sub/nested.py: both tools pass cleanly"

rc=0
AA2_MUTATION_TOOLS=cosmic-ray AA2_MUTATION_CR_WORKERS=2 \
    AA2_MUTATION_TMP=$T/tmp_tools_par AA2_MUTATION_REPORT_DIR=$T/rep_tools_par \
    "$R/tools/mutation_changed.sh" HEAD~1 tools/helper.py tests.test_tools_helper > /dev/null 2> "$T/run_tools_par.err" || rc=$?
[ "$rc" = 3 ] || { cat "$T/run_tools_par.err" >&2; fail "parallel tools/helper.py exited $rc, want 3 (fermut skipped)"; }
grep -q '^tools/helper.py:10 | - | [^-]' "$T/rep_tools_par/report.txt" || fail "parallel tools/helper.py missed tools/helper.py:10"
groups_gone "$T/run_tools_par.err" || fail "a parallel tools/ worker survived"
note "tools/helper.py parallel Cosmic Ray: passed with workers in repo root"

R_MIX=$T/repo_mixed
make_tools_repo "$R_MIX"
cat > "$R_MIX/app/tests/test_mixed.py" <<'EOF'
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from pkg import calc
from tools import helper


class MixedTests(unittest.TestCase):
    def test_mixed(self):
        self.assertEqual(calc.extra(2), 3)
        self.assertEqual(helper.checked(5), 6)
        helper.noise(2)
        helper.unchecked(2)
EOF
g -C "$R_MIX" add app/tests/test_mixed.py
g -C "$R_MIX" commit -q -m "add mixed test"
rc=0
AA2_MUTATION_TMP=$T/tmp_mixed AA2_MUTATION_REPORT_DIR=$T/rep_mixed \
    "$R_MIX/tools/mutation_changed.sh" HEAD~2 app/pkg/calc.py tools/helper.py tests.test_mixed > /dev/null 2> "$T/run_mixed.err" || rc=$?
[ "$rc" = 0 ] || { cat "$T/run_mixed.err" >&2; fail "mixed app/+tools/ run exited $rc, want 0"; }
grep -q '^modules:    app/pkg/calc.py tools/helper.py$' "$T/rep_mixed/report.txt" || fail "mixed report header mismatch"
grep -q '^tools/helper.py:10 | [^-].* | [^-]' "$T/rep_mixed/report.txt" || fail "mixed run did not merge tools/helper.py:10"
note "mixed app/+tools/: both tools pass and report repo-relative paths"

for bad in \
    "tools/../app/pkg/calc.py" \
    "tools/sub/../helper.py" \
    "../outside.py" \
    "tools/./helper.py" \
    "tools//helper.py" \
    "app/tools/helper.py" \
    "tools/missing.py" \
    "tools/note.sh" \
    "tools/untracked.py" \
    "/etc/passwd"; do
    rc=0
    AA2_MUTATION_TMP=$T/tmp_bad "$R/tools/mutation_changed.sh" HEAD~1 "$bad" tests.test_tools_helper > /dev/null 2>&1 || rc=$?
    [ "$rc" = 2 ] || fail "refusal for '$bad': exit $rc, want 2"
done
rc=0
AA2_MUTATION_TMP=$T/tmp_bad AA2_MUTATION_REPORT_DIR=$T/rep_bad \
    "$R/tools/mutation_changed.sh" HEAD~1 tools/listening_lab/ignored.py tests.test_tools_helper > /dev/null 2> "$T/run_ignored.err" || rc=$?
[ "$rc" = 1 ] || fail "excluded tools/listening_lab/ignored.py: exit $rc, want 1"
grep -q 'not available in the scratch copy' "$T/run_ignored.err" || fail "excluded file did not give clear error"

# Tracked symlinks under both tools/ and app/ (plus symlinked parent dirs and
# materialized 120000 entries) must be refused without touching external targets.
R_SYM=$T/repo_sym
OUT_SYM=$T/outside_target.py
printf 'def keep(x):\n    return x + 1\n' > "$OUT_SYM"
chmod 444 "$OUT_SYM"
sym_stat_before=$(stat -c '%i %Y %s %a' "$OUT_SYM")
make_tools_repo "$R_SYM"
mkdir -p "$R_SYM/tools/realdir" "$R_SYM/app/realdir"
printf 'def x(): return 1\n' > "$R_SYM/tools/sym_from_reg.py"
printf 'def y(): return 1\n' > "$R_SYM/app/sym_from_reg.py"
ln -s "$OUT_SYM" "$R_SYM/tools/sym_both.py"
ln -s "$OUT_SYM" "$R_SYM/app/sym_both.py"
ln -s "../app/pkg/calc.py" "$R_SYM/tools/sym_in_repo.py"
ln -s "missing.py" "$R_SYM/tools/sym_broken.py"
ln -s "realdir" "$R_SYM/tools/symdir"
printf 'def z(): return 1\n' > "$R_SYM/tools/realdir/inside.py"
ln -s "realdir" "$R_SYM/app/symdir"
printf 'def w(): return 1\n' > "$R_SYM/app/realdir/inside.py"
mat_oid=$(printf '%s' "$OUT_SYM" | g -C "$R_SYM" hash-object -w --stdin)
g -C "$R_SYM" update-index --add --cacheinfo "120000,$mat_oid,tools/sym_mat.py"
printf '%s' "$OUT_SYM" > "$R_SYM/tools/sym_mat.py"
g -C "$R_SYM" add tools/sym_from_reg.py app/sym_from_reg.py tools/sym_both.py app/sym_both.py \
    tools/sym_in_repo.py tools/sym_broken.py tools/symdir tools/realdir/inside.py \
    app/symdir app/realdir/inside.py
g -C "$R_SYM" commit -q -m "sym base"
rm "$R_SYM/tools/sym_from_reg.py" "$R_SYM/app/sym_from_reg.py"
ln -s "$OUT_SYM" "$R_SYM/tools/sym_from_reg.py"
ln -s "$OUT_SYM" "$R_SYM/app/sym_from_reg.py"
g -C "$R_SYM" add tools/sym_from_reg.py app/sym_from_reg.py
g -C "$R_SYM" commit -q -m "sym head"
for sym_target in \
    "tools/sym_from_reg.py" \
    "tools/sym_both.py" \
    "tools/sym_in_repo.py" \
    "tools/sym_broken.py" \
    "tools/sym_mat.py" \
    "tools/symdir/inside.py" \
    "app/sym_from_reg.py" \
    "app/sym_both.py" \
    "app/symdir/inside.py"; do
    rc=0
    AA2_MUTATION_TMP=$T/tmp_sym AA2_MUTATION_REPORT_DIR=$T/rep_sym \
        AA2_MUTATION_TOOLS=cosmic-ray \
        "$R_SYM/tools/mutation_changed.sh" HEAD~1 "$sym_target" tests.test_tools_helper > /dev/null 2> "$T/run_sym.err" || rc=$?
    [ "$rc" = 2 ] || { cat "$T/run_sym.err" >&2; fail "symlink refusal for '$sym_target': exit $rc, want 2"; }
    grep -q 'symlink' "$T/run_sym.err" || { cat "$T/run_sym.err" >&2; fail "symlink refusal for '$sym_target' lacked symlink message"; }
done
sym_stat_after=$(stat -c '%i %Y %s %a' "$OUT_SYM")
chmod 644 "$OUT_SYM"
[ "$sym_stat_before" = "$sym_stat_after" ] || fail "external target was touched: '$sym_stat_before' -> '$sym_stat_after'"
[ "$(cat "$OUT_SYM")" = "$(printf 'def keep(x):\n    return x + 1')" ] || fail "external target content changed"
note "tools/ and app/ symlink refusals: tracked, broken, materialized 120000, and parent-dir symlinks refused; external target untouched"
note "tools/ refusals: traversal, non-.py, missing, untracked, app/tools/, absolute, and excluded paths rejected"

note "PASS"
