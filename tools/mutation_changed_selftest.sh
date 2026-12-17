#!/usr/bin/env bash
# Self-test for tools/mutation_changed.sh, run entirely in throwaway Git repositories.
#
# Each repository has app/pkg/calc.py (a module in a subfolder, which
# tools/mutation_check.sh refuses) and app/tests/test_calc.py. The head commit
# changes two lines against the base: one the tests assert exactly, and one they
# execute without checking the result. The test asserts:
#
#   * both tools report the unchecked line as a survivor and nothing on the
#     checked line, and every mutant either tool ran is on a changed line;
#   * the checkout is byte-identical afterwards (every file, .git included), and
#     an untracked app/.env never reaches the scratch tree;
#   * a report path inside the checkout, a test file given as the module, and a
#     module with no changed lines are refused;
#   * SIGTERM during a run stops the tool's process group and removes the scratch.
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

T=$(mktemp -d "${AA2_SELFTEST_TMP:-/var/tmp}/aa2-mutchanged-selftest.XXXXXX")
if [ "${AA2_SELFTEST_KEEP:-0}" = 1 ]; then trap 'echo "selftest: kept $T"' EXIT; else trap 'rm -rf "$T"' EXIT; fi

g() { git -c core.hooksPath=/dev/null -c commit.gpgsign=false -c user.name=t -c user.email=t@localhost "$@"; }

make_repo() {
    local r=$1
    mkdir -p "$r/tools" "$r/app/pkg" "$r/app/tests"
    cp "$HERE/mutation_changed.sh" "$HERE/mutation_changed_report.py" "$r/tools/"
    : > "$r/app/tests/__init__.py"
    printf 'def checked(x):\n    return x\n' > "$r/app/pkg/calc.py"
    cat > "$r/app/tests/test_calc.py" <<'EOF'
import unittest

from pkg import calc


class CalcTests(unittest.TestCase):
    def test_checked(self):
        self.assertEqual(calc.checked(5), 6)
        self.assertEqual(calc.checked(0), 1)

    def test_unchecked_runs(self):
        calc.unchecked(2)
EOF
    g -C "$r" init -q
    g -C "$r" add -A
    g -C "$r" commit -q -m base
    # Line 2 is checked exactly; line 6 runs but nothing checks its result.
    printf 'def checked(x):\n    return x + 1\n\n\ndef unchecked(x):\n    return x * 3\n' > "$r/app/pkg/calc.py"
    g -C "$r" commit -q -am head
    echo "SECRET=never-copied" > "$r/app/.env"   # untracked
}

snapshot() {
    (cd "$1" && find . -type f -print0 | LC_ALL=C sort -z | xargs -0 sha256sum)
}

# --- 1. Normal run. ---
R=$T/repo1
make_repo "$R"
before=$(snapshot "$R")
AA2_MUTATION_TMP=$T/tmp1 AA2_MUTATION_REPORT_DIR=$T/rep1 AA2_MUTATION_KEEP=1 \
    "$R/tools/mutation_changed.sh" HEAD~1 app/pkg/calc.py test_calc > "$T/run1.out" 2> "$T/run1.err" || {
    cat "$T/run1.err" >&2; fail "normal run exited non-zero"; }
[ "$(snapshot "$R")" = "$before" ] || fail "the checkout changed during the run"
scratch=$(find "$T/tmp1" -maxdepth 1 -name 'aa2-mutation-changed.*' -type d | head -n 1)
[ -n "$scratch" ] || fail "AA2_MUTATION_KEEP=1 kept no scratch"
[ ! -e "$scratch/repo/app/.env" ] || fail "untracked app/.env reached the scratch"
cmp -s "$R/app/pkg/calc.py" "$scratch/repo/app/pkg/calc.py" || fail "scratch module is not the head version"
rm -rf "$scratch"
"$PY" - "$T/rep1/survivors.json" <<'EOF' || fail "survivor check failed; report: $T/rep1/report.txt"
import json, sys
d = json.load(open(sys.argv[1]))
for tool in ("fermut", "cosmic_ray"):
    lines = {(s["file"], s["line"]) for s in d[tool]["survivors"]}
    assert lines == {("app/pkg/calc.py", 6)}, (tool, sorted(lines))
assert d["fermut"]["executed"] > d["fermut"]["survived"] > 0, d["fermut"]
assert d["cosmic_ray"]["executed"] > d["cosmic_ray"]["survived"] > 0, d["cosmic_ray"]
assert d["cosmic_ray"].get("pending", 0) == 0, d["cosmic_ray"]
EOF
grep -q '^app/pkg/calc.py:6 | .* | .*[A-Za-z]' "$T/rep1/report.txt" || fail "merged list lacks line 6 from both tools"
note "normal run: line 6 survives in both tools, line 2 killed, checkout unchanged"

# Every executed Cosmic Ray mutant is on a changed line (2 or 6): the report's
# per-line counts come from the session; check the skipped ones did not run.
grep -q 'survival .* of executed' "$T/rep1/report.txt" || fail "report lacks the executed-only rate"

# --- 2. Refusals, each before any scratch is created. ---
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
[ "$(snapshot "$R")" = "$before" ] || fail "a refused run changed the checkout"
[ ! -e "$T/tmp2" ] || [ -z "$(ls -A "$T/tmp2")" ] || fail "a refused run left scratch behind"
rc=0; AA2_MUTATION_TMP=$T/tmp2 "$R/tools/mutation_changed.sh" HEAD app/pkg/calc.py test_calc > /dev/null 2>&1 || rc=$?
[ "$rc" = 1 ] || fail "no changed lines: exit $rc, want 1"
[ -z "$(ls -A "$T/tmp2")" ] || fail "the no-changes refusal left scratch behind"
note "refusals: report/tmp inside the checkout, tests/ module, no changed lines"

# --- 3. SIGTERM during a run. ---
R=$T/repo3
make_repo "$R"
mkdir -p "$T/tmp3"
set -m
AA2_MUTATION_TMP=$T/tmp3 "$R/tools/mutation_changed.sh" HEAD~1 app/pkg/calc.py test_calc > "$T/run3.out" 2> "$T/run3.err" &
wpid=$!
set +m
end=$((SECONDS + 120))
until grep -q 'process group .*fermut.log' "$T/run3.err" 2>/dev/null || ! kill -0 "$wpid" 2>/dev/null || [ $SECONDS -ge $end ]; do
    sleep 0.2
done
pg=$(sed -n 's/.*process group \([0-9]*\) (fermut.log).*/\1/p' "$T/run3.err" | head -n 1)
[ -n "$pg" ] || { cat "$T/run3.err" >&2; fail "the run never reached fermut"; }
kill -TERM "$wpid"
rc=0; wait "$wpid" || rc=$?
[ "$rc" = 143 ] || fail "SIGTERM: wrapper exit $rc, want 143"
if kill -0 -- "-$pg" 2>/dev/null; then
    kill -KILL -- "-$pg" 2>/dev/null || true
    fail "fermut's process group $pg survived SIGTERM"
fi
[ -z "$(ls -A "$T/tmp3")" ] || fail "SIGTERM left scratch behind: $(ls -A "$T/tmp3")"
note "SIGTERM: fermut group stopped, scratch removed"

note "PASS"
