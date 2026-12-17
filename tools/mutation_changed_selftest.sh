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
#   * AA2_MUTATION_TOOLS=cosmic-ray with AA2_MUTATION_CR_WORKERS=2 gives the
#     serial counts even when every first run in a worker fails (a flaky
#     test; each kill is rechecked), the tests ran in the workers' copies
#     (module copies private, the rest hard links on tmpfs), workers listen on
#     127.0.0.1, the skipped tool and an unchanged named module are WARNINGs
#     (exit 3), and no worker survives;
#   * AA2_MUTATION_CR_MAX_SECS stops Cosmic Ray, reports executed of planned and
#     exits 3; a run where Cosmic Ray finds no mutant warns and exits 3;
#   * with stub tools: a Cosmic Ray crash keeps its log, its message and
#     fermut's finished results; a tool that leaves the module edited is
#     fatal; SIGTERM reaches every process in the tool's group;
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
    AA2_MUTATION_KEEP SELFTEST_MARK_DIR SELFTEST_SLOW STUB_FERMUT STUB_CR_EXEC

# Exact counts of the control run (fermut 0.9.3, cosmic-ray 8.9.0).
FERMUT_EXECUTED=${SELFTEST_FERMUT_EXECUTED:-24}
CR_EXECUTED=${SELFTEST_CR_EXECUTED:-39}

T=$(mktemp -d "${AA2_SELFTEST_TMP:-/var/tmp}/aa2-mutchanged-selftest.XXXXXX")
# A small tmpfs dir for the parallel run: tmpfs has no reflink, so the
# workers' hard-link copies are exercised. Falls back to $T.
SHM=$(mktemp -d /dev/shm/aa2-mutchanged-selftest.XXXXXX 2>/dev/null || mktemp -d "$T/shm.XXXXXX")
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
    cp "$HERE/mutation_changed.sh" "$HERE/mutation_changed_report.py" "$r/tools/"
    : > "$r/app/tests/__init__.py"
    printf 'def checked(x):\n    return x\n\n\ndef noise(x):\n    return x * 7\n' > "$r/app/pkg/calc.py"
    printf 'def other(x):\n    return x - 1\n' > "$r/app/pkg/other.py"
    cat > "$r/app/tests/test_calc.py" <<'EOF'
import hashlib
import os
import time
import unittest

from pkg import calc


def _mark():
    d = os.environ.get("SELFTEST_MARK_DIR")
    if d:
        with open(os.path.join(d, str(os.getpid())), "w") as f:
            f.write(os.path.abspath(calc.__file__))
    flaky = os.environ.get("SELFTEST_FLAKY_ONCE")
    if flaky and "/worker" in os.path.abspath(calc.__file__):
        # A flaky test: fails the first run of each module version in a worker.
        with open(calc.__file__, "rb") as f:
            seen = os.path.join(flaky, hashlib.sha256(f.read()).hexdigest())
        if not os.path.exists(seen):
            open(seen, "w").close()
            raise AssertionError("simulated flaky failure")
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

# --- 1. Normal run: both tools, serial. ---
R=$T/repo1
make_repo "$R"
before=$(snapshot "$R")
mkdir -p "$T/ramlike"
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

# --- 3. Parallel Cosmic Ray, fermut skipped, one unchanged named module. ---
R=$T/repo3
make_repo "$R"
before=$(snapshot "$R")
mkdir -p "$T/mark3" "$T/flaky3"
rc=0
SELFTEST_FLAKY_ONCE=$T/flaky3 SELFTEST_MARK_DIR=$T/mark3 AA2_MUTATION_TOOLS=cosmic-ray AA2_MUTATION_CR_WORKERS=2 AA2_MUTATION_KEEP=1 \
    AA2_MUTATION_TMP=$SHM/tmp3 AA2_MUTATION_REPORT_DIR=$T/rep3 \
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
if [ "$(stat -f -c %T "$SHM")" = tmpfs ]; then
    [ "$(stat -c %i "$scratch/worker1/app/tests/test_calc.py")" = "$(stat -c %i "$scratch/repo/app/tests/test_calc.py")" ] || \
        fail "on tmpfs the worker copy should be hard links"
fi
rm -rf "$scratch"
grep -q '^WARNING: fermut skipped: AA2_MUTATION_TOOLS=cosmic-ray' "$T/rep3/report.txt" || fail "no WARNING for the skipped tool"
grep -q '^WARNING: app/pkg/other.py has no added or changed lines' "$T/rep3/report.txt" || \
    fail "no WARNING for the unchanged named module"
grep -q "^executed $cr_exec of $cr_exec planned  killed $cr_killed .* survived $cr_surv " "$T/rep3/report.txt" || \
    fail "parallel counts differ from the serial run ($cr_exec executed, $cr_killed killed, $cr_surv survived)"
got=$(merged_lines "$T/rep3/report.txt")
[ "$got" = "app/pkg/calc.py:10 app/pkg/calc.py:16 " ] || fail "parallel survivor lines '$got'"
grep -q 'cosmic_ray_workers=2' "$T/rep3/report.txt" || fail "report does not record the workers"
# Every mutant's first run in a worker failed (a simulated flaky test): only
# the recheck of each kill brings the counts back to the serial ones.
rechecked=$(sed -n 's/.*cosmic_ray_kills_rechecked=\([0-9]*\).*/\1/p' "$T/rep3/report.txt")
flips=$(sed -n 's/.*cosmic_ray_recheck_flips=\([0-9]*\).*/\1/p' "$T/rep3/report.txt")
[ -n "$rechecked" ] && [ -n "$flips" ] && [ "$flips" -gt 0 ] && [ "$flips" = $((rechecked - cr_killed)) ] || \
    fail "kill recheck: rechecked '$rechecked', flipped '$flips', want flipped = rechecked - $cr_killed > 0"
for w in 1 2; do
    grep -q '^======== Running on http://127\.0\.0\.1:[0-9]* ========$' "$T/rep3/cosmic_ray_worker$w.log" || \
        fail "worker $w did not listen on 127.0.0.1 only"
done
ran_in=$(awk 1 "$T/mark3"/* | sed 's#.*/aa2-mutation-changed\.[^/]*/##' | sort | uniq -c | awk '{print $2"="$1}' | tr '\n' ' ')
case "$ran_in" in
    *repo/app/pkg/calc.py=1\ *worker1/app/pkg/calc.py=*worker2/app/pkg/calc.py=*) ;;
    *) fail "tests did not run in both worker copies (baseline only in repo/): $ran_in" ;;
esac
note "parallel: 2 workers match the serial counts after $flips of $rechecked flaky kills flipped on recheck; tests ran in the workers' copies; WARNINGs, exit 3"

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

# --- 6. Stub tools. ---
REAL_BIN=$(dirname "$PY")
S=$T/stubbin
mkdir -p "$S"
printf '#!/usr/bin/env bash\nexec %q "$@"\n' "$PY" > "$S/python"
printf '#!/usr/bin/env bash\nexec %q "$@"\n' "$REAL_BIN/cr-filter-git" > "$S/cr-filter-git"
cat > "$S/fermut" <<EOF
#!/usr/bin/env bash
case "\${STUB_FERMUT:-}:\${1:-}" in
    *:--version|:*) exec $(printf %q "$REAL_BIN/fermut") "\$@" ;;
    tamper:*) echo "# tampered" >> app/pkg/calc.py; exit 0 ;;
    hang:*)
        bash -c 'trap "echo got-term > \$STUB_MARK; exit 0" TERM; while :; do sleep 0.1; done' &
        wait ;;
esac
EOF
cat > "$S/cosmic-ray" <<EOF
#!/usr/bin/env bash
if [ "\${1:-}" = exec ] && [ "\${STUB_CR_EXEC:-}" = crash ]; then
    echo "simulated cosmic-ray crash" >&2
    exit 3
fi
exec $(printf %q "$REAL_BIN/cosmic-ray") "\$@"
EOF
chmod +x "$S"/*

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

note "PASS"
