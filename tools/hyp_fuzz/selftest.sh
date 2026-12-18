#!/usr/bin/env bash
# Self-test for tools/hyp_fuzz/run.sh: a tiny repository with one planted bug.
#
#   tools/hyp_fuzz/selftest.sh [--budget 60] [--keep]
#
# Checks, each printed as PASS or FAIL:
#  1. only the module that imports hypothesis is fuzzed;
#  2. the fuzz run finds the planted bug and the report shows the shrunk example
#     ([1000]) and that it also fails under app/env;
#  3. neither the passing property nor a plain (non-Hypothesis) test is reported;
#  4. the database is packed, and `run.sh replay` reproduces the stored failure
#     from it without fuzzing again;
#  5. a fuzz run stopped with SIGTERM leaves no fuzz process and no scratch tree.
# Exit 0 only if every check passes. Uses the real fuzz venv (built on first use).
set -uo pipefail
unset ARGV0 GIT_DIR GIT_WORK_TREE GIT_EDITOR
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
TOOL_REPO=$(cd "$HERE/../.." && pwd)
RUN="$HERE/run.sh"
BUDGET=60
KEEP=0
while [ $# -gt 0 ]; do
  case "$1" in
    --budget) BUDGET=$2; shift 2 ;;
    --keep) KEEP=1; shift ;;
    *) echo "usage: $0 [--budget SECONDS] [--keep]" >&2; exit 2 ;;
  esac
done

FAILED=0
pass() { echo "PASS: $*"; }
fail() { echo "FAIL: $*"; FAILED=1; }

ST=$(mktemp -d /var/tmp/aa2-hypfuzz-selftest.XXXXXX)
BG_PID=''
finish() {
  if [ -n "$BG_PID" ] && kill -0 "$BG_PID" 2>/dev/null; then kill -TERM "$BG_PID"; fi
  if [ "$KEEP" -eq 1 ]; then echo "kept $ST"; else rm -rf -- "$ST"; fi
}
trap finish EXIT

work_dirs() { find /var/tmp -maxdepth 1 -name 'aa2-hypfuzz-work.*' -newer "$ST/stamp" 2>/dev/null | sort; }

# A tiny repository with the real shared Hypothesis profile.
REPO="$ST/repo"
mkdir -p "$REPO/app/tests"
: > "$REPO/app/tests/__init__.py"
cp -- "$TOOL_REPO/app/tests/hypothesis_profile.py" "$REPO/app/tests/"
cat > "$REPO/app/tests/test_property_planted.py" <<'PY'
import unittest

from tests import hypothesis_profile  # noqa: F401 - loads the shared profile
from hypothesis import given, settings, strategies as st


class PlantedTests(unittest.TestCase):
    @given(st.lists(st.integers(min_value=0, max_value=10_000)))
    def test_planted_sum_bound(self, values):
        # Planted bug: this bound does not hold for large values.
        self.assertLess(sum(values), 1000)

    @given(st.text())
    def test_utf8_round_trip(self, text):
        self.assertEqual(text.encode("utf-8").decode("utf-8"), text)

    def test_ci_profile_is_derandomized(self):
        # Like test_hypothesis_profile: true under the CI profile, false under
        # the fuzz profile. The fuzz run must not report plain tests.
        self.assertTrue(settings.default.derandomize)
PY
cat > "$REPO/app/tests/test_plain.py" <<'PY'
import unittest


class PlainTests(unittest.TestCase):
    def test_plain(self):
        self.assertTrue(True)
PY
git -C "$REPO" init -q
git -C "$REPO" add -A
git -C "$REPO" -c user.name=selftest -c user.email=selftest@example.invalid commit -qm planted
touch "$ST/stamp"

echo "== fuzz (${BUDGET}s)"
OUT="$ST/run1"
"$RUN" fuzz --repo "$REPO" --budget "$BUDGET" --procs 1 --out "$OUT" > "$ST/fuzz1.out" 2>&1
rc=$?
cat "$ST/fuzz1.out"
[ "$rc" -eq 0 ] || fail "fuzz exited $rc"

modules=$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["modules"])' "$OUT/meta.json" 2>&1)
if [ "$modules" = "['tests/test_property_planted.py']" ]; then
  pass "only the hypothesis module was selected"
else
  fail "selected modules: $modules"
fi

report=$(find "$OUT" -name report.md | sort | head -n 1)
if [ -n "$report" ] && grep -q 'test_planted_sum_bound' "$report" \
    && grep -q "'values': \[1000\]" "$report" \
    && grep -q 'Under app/env (Python 3\.10.*\*\*fails\*\*' "$report"; then
  pass "planted bug found, shrunk to [1000], also fails under app/env"
else
  fail "planted bug not reported as expected (${report:-no report})"
  [ -n "$report" ] && cat "$report"
fi
if [ -n "$report" ] && ! grep -q 'test_utf8_round_trip' "$report" \
    && ! grep -q 'test_ci_profile_is_derandomized' "$report"; then
  pass "neither the passing property nor the plain test is reported"
else
  fail "the passing property or the plain test appears in the report"
fi

echo "== replay"
"$RUN" replay "$OUT" > "$ST/replay.out" 2>&1
rc=$?
cat "$ST/replay.out"
count=$(find "$OUT" -name report.md | wc -l)
second=$(find "$OUT" -name report.md | sort | tail -n 1)
if [ "$rc" -eq 0 ] && [ "$count" -eq 2 ] && [ -f "$OUT/db.tar.gz" ] && [ ! -e "$OUT/db" ] && grep -q "'values': \[1000\]" "$second" \
    && grep -q '\*\*fails\*\*' "$second" && ! grep -q 'test_utf8_round_trip' "$second"; then
  pass "replay reproduced the stored failure without fuzzing"
else
  fail "replay rc=$rc reports=$count"
fi
if [ -z "$(work_dirs)" ]; then
  pass "no scratch tree left after normal exit"
else
  fail "scratch trees left: $(work_dirs)"
fi

echo "== SIGTERM during fuzz"
OUT2="$ST/run2"
"$RUN" fuzz --repo "$REPO" --budget 600 --procs 1 --out "$OUT2" > "$ST/fuzz2.out" 2>&1 &
BG_PID=$!
end=$((SECONDS + 300))
until [ -s "$OUT2/fuzz.pid" ] || [ "$SECONDS" -ge "$end" ]; do sleep 1; done
end=$((SECONDS + 60))
until grep -q 'fuzz' "$OUT2/fuzz.log" 2>/dev/null || [ "$SECONDS" -ge "$end" ]; do sleep 1; done
fuzz_pid=$(cat "$OUT2/fuzz.pid" 2>/dev/null || true)
kill -TERM "$BG_PID"
end=$((SECONDS + 120))
while kill -0 "$BG_PID" 2>/dev/null && [ "$SECONDS" -lt "$end" ]; do sleep 1; done
if kill -0 "$BG_PID" 2>/dev/null; then
  fail "run.sh still running 120s after SIGTERM"
else
  wait "$BG_PID"
  rc=$?
  BG_PID=''
  [ "$rc" -eq 130 ] && pass "run.sh exited 130 on SIGTERM" || fail "run.sh exited $rc on SIGTERM"
fi
if [ -n "$fuzz_pid" ] && ! kill -0 "$fuzz_pid" 2>/dev/null \
    && ! ps -e -o pgid= | awk -v p="$fuzz_pid" '$1 == p { found = 1 } END { exit !found }'; then
  pass "fuzz process group $fuzz_pid is gone"
else
  fail "fuzz process group ${fuzz_pid:-unknown} still alive or never started"
fi
if [ -z "$(work_dirs)" ]; then
  pass "no scratch tree left after SIGTERM"
else
  fail "scratch trees left: $(work_dirs)"
fi

if [ "$FAILED" -eq 0 ]; then echo "SELFTEST OK"; else echo "SELFTEST FAILED"; fi
exit "$FAILED"
