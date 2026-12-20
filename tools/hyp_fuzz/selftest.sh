#!/usr/bin/env bash
# Self-test for tools/hyp_fuzz/run.sh: tiny repositories with one planted bug.
#
#   tools/hyp_fuzz/selftest.sh [--budget 60] [--keep]
#
# Checks, each printed as PASS or FAIL:
#  1. only the module that imports hypothesis is fuzzed, and the run records
#     that exactly its 2 property tests ran examples;
#  2. the fuzz run finds the planted bug and the report shows the shrunk example
#     ([1000]) and that it also fails under app/env;
#  3. neither the passing property nor a plain (non-Hypothesis) test is reported,
#     and exactly one example is recorded for the failing test;
#  4. the database is packed, and `run.sh replay` reproduces the stored failure
#     from it without fuzzing again; a replay of an empty database reports no
#     failure for the planted property (replay generates nothing new);
#  5. a run that fuzzed or replayed nothing exits 3 with "Run incomplete": a
#     mistyped module, a module with no Hypothesis test, and a test that never
#     runs an example;
#  6. `--procs` above the maximum is refused, and so is an --out that already
#     holds a database (an archive, or only db/); a run at the maximum has at
#     most 4 processes in its fuzz process group;
#  7. the memory check polls at least every 2 s, the memory stop acts
#     within 2 s of available memory falling and not before, and both avail_gb
#     and stop_avail_kb use only the first MemAvailable line (run first, so the
#     memory code is verified with known values before any real run);
#  8. SIGTERM, SIGINT, and a second SIGTERM during cleanup each leave no fuzz
#     process and no scratch tree, and the example database packed;
#  9. Ctrl-C while the normal pack writes the archive still leaves a complete
#     one; Ctrl-C while it deletes db/ keeps the complete archive and the run's
#     own stop reason; Ctrl-C during the cleanup after a normal exit is
#     ignored: exit 0 and no scratch tree;
# 10. a tar failure in the normal pack exits 2 as a pack failure: no archive and
#     no .part left, db/ kept, and meta.json keeps the run's stop reason;
# 11. a tar failure during signal cleanup exits 130, leaves no archive or .part,
#     keeps db/, and records both the interruption and pack: failed;
# 12. a full disk during the normal pack (ulimit -f 64) still exits 2 and leaves
#     meta.json intact and valid JSON (atomic write_json), a main-flow
#     write_json failure exits nonzero before fuzzing starts, a new meta.json
#     keeps mode 0666 & ~umask (0644 under umask 022, 0600 under umask 077),
#     and an existing meta.json keeps its mode (0640) across later writes.
# A case whose run.sh output explains a failure prints that output. A case whose
# run was refused or stopped by this machine (too little available memory, or no
# uv) is INVALID, not FAIL, only after this script verifies the same precondition
# (including the expected memory floor) itself; if the precondition actually
# holds or the floor disagrees, the case is FAIL. A mid-run low-memory stop that
# recovers before this script checks stays INVALID when run.sh's recorded reading
# matches the stop.
# Exit status: 0 every check passed, 1 a check failed, 2 refused to start
# (SIGINT ignored), 4 no check failed but a case was INVALID: rerun when the
# machine has more memory free. Uses the real fuzz venv (built on first use).
set -uo pipefail
unset ARGV0 GIT_DIR GIT_WORK_TREE GIT_EDITOR
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
TOOL_REPO=$(cd "$HERE/../.." && pwd)
RUN="$HERE/run.sh"
MEMINFO=${AA2_HYPFUZZ_MEMINFO:-/proc/meminfo}
FLOOR=${AA2_HYPFUZZ_MIN_AVAIL_GB:-14}
BUDGET=60
KEEP=0
while [ $# -gt 0 ]; do
  case "$1" in
    --budget) BUDGET=$2; shift 2 ;;
    --keep) KEEP=1; shift ;;
    *) echo "usage: $0 [--budget SECONDS] [--keep]" >&2; exit 2 ;;
  esac
done

# The SIGINT and Ctrl-C checks need SIGINT at its default. A shell started with
# `&` from a script (or under nohup) inherits it ignored, and bash can neither
# trap nor reset a signal ignored on entry, so those checks would fail for a
# reason that has nothing to do with run.sh.
if [ -n "$(trap -p INT)" ]; then
  echo "selftest: SIGINT is ignored in this shell (started with & or nohup from a script?);" \
    "start it with SIGINT at its default (from a terminal, or reset it before exec)" >&2
  exit 2
fi

FAILED=0
FAILS=0
INVALID=0
CASE_FAILS=0
pass() { echo "PASS: $*"; }
fail() { echo "FAIL: $*"; FAILED=1; FAILS=$((FAILS + 1)); }
show_output() {
  # show_output FILE: run.sh's stdout and stderr for one case.
  echo "---- run.sh output ($(basename "$1")) ----"
  cat "$1" 2>/dev/null || echo "(no output file)"
  echo "---- end of run.sh output ----"
}
case_start() { CASE_FAILS=$FAILS; }
case_end() {
  # case_end FILE: print run.sh's output if a check in this case failed.
  [ "$FAILS" -gt "$CASE_FAILS" ] && show_output "$1"
  return 0
}
self_avail_gb() {
  awk '/^MemAvailable:/ { printf "%d", $2 / 1048576 }' "$MEMINFO" 2>/dev/null
}
env_reason() {
  # env_reason OUTFILE [RUN_DIR]: print a tagged line if run.sh refused or
  # stopped the run claiming a machine precondition (uv or memory below floor);
  # print nothing otherwise. Tags: "uv:<msg>" or "mem:<start|stop>:<got>:<need>:<msg>".
  local line stop got need
  line=$(grep -m1 -oE 'error: uv is required.*' "$1" 2>/dev/null)
  if [ -n "$line" ]; then printf 'uv:%s\n' "${line#error: }"; return; fi
  line=$(grep -m1 -oE 'error: only [0-9]+ GB available; need [0-9]+' "$1" 2>/dev/null)
  if [ -n "$line" ] && echo "$line" | awk '{ exit !($3 + 0 < $NF + 0) }'; then
    got=$(echo "$line" | awk '{ print $3 + 0 }')
    need=$(echo "$line" | awk '{ print $NF + 0 }')
    printf 'mem:start:%s:%s:%s\n' "$got" "$need" "${line#error: }"
    return
  fi
  if [ -n "${2:-}" ] && [ -f "$2/meta.json" ]; then
    stop=$(meta "$2" fuzz_stop)
    if echo "$stop" | grep -qE 'available memory fell below [0-9]+ GB \([0-9]+ GB\)$' \
        && echo "$stop" | awk '{ gsub(/[()]/, ""); exit !($(NF - 1) + 0 < $(NF - 3) + 0) }'; then
      got=$(echo "$stop" | awk '{ gsub(/[()]/, ""); print $(NF - 1) + 0 }')
      need=$(echo "$stop" | awk '{ gsub(/[()]/, ""); print $(NF - 3) + 0 }')
      printf 'mem:stop:%s:%s:%s\n' "$got" "$need" "$stop"
    fi
  fi
}
invalid_if_env() {
  # invalid_if_env LABEL OUTFILE [RUN_DIR]: verify run.sh's claimed machine
  # precondition independently. If it really fails (or recovered after a
  # mid-run stop whose recorded reading matches), mark INVALID and return 0.
  # If the precondition actually holds here or the floor disagrees, mark FAIL
  # (run.sh is broken) and return 1 so the caller does not treat it as INVALID.
  local claim kind rest src got need reason self_avail uv_path rec_kb rec_gb
  claim=$(env_reason "$2" "${3:-}")
  [ -n "$claim" ] || return 1
  kind=${claim%%:*}
  rest=${claim#*:}
  if [ "$kind" = uv ]; then
    uv_path=$(command -v uv 2>/dev/null || true)
    if [ -n "$uv_path" ]; then
      fail "$1: run.sh reported uv missing, but $uv_path is on PATH"
      return 1
    fi
    reason=$rest
  else
    src=${rest%%:*}; rest=${rest#*:}
    got=${rest%%:*}; rest=${rest#*:}
    need=${rest%%:*}; reason=${rest#*:}
    if [ "$need" -ne "$FLOOR" ]; then
      fail "$1: run.sh used a memory floor of $need GB; expected $FLOOR GB"
      return 1
    fi
    self_avail=$(self_avail_gb)
    if ! [[ "$self_avail" =~ ^[0-9]+$ ]]; then
      fail "$1: run.sh reported $got GB available (need $FLOOR GB), but $MEMINFO shows unreadable GB"
      return 1
    fi
    # Allow up to ~1 GB above the integer floor for the time between readings.
    if [ "$self_avail" -gt "$FLOOR" ]; then
      if [ "$src" = stop ] && [ -n "${3:-}" ] && [ -f "$3/meta.json" ]; then
        rec_kb=$(meta "$3" fuzz_mem_avail_kb)
        if [[ "$rec_kb" =~ ^[0-9]+$ ]]; then
          rec_gb=$(( rec_kb / 1048576 ))
          if [ "$rec_gb" -eq "$got" ] && [ "$rec_gb" -lt "$FLOOR" ]; then
            reason="$reason; memory recovered to ${self_avail} GB after run.sh saw ${got} GB"
          else
            fail "$1: run.sh reported $got GB available (need $FLOOR GB), but recorded ${rec_gb} GB and $MEMINFO shows ${self_avail} GB"
            return 1
          fi
        else
          fail "$1: run.sh reported $got GB available (need $FLOOR GB), but $MEMINFO shows ${self_avail} GB (no recorded reading)"
          return 1
        fi
      else
        fail "$1: run.sh reported $got GB available (need $FLOOR GB), but $MEMINFO shows ${self_avail} GB"
        return 1
      fi
    fi
  fi
  echo "INVALID: $1: run.sh did not test anything: $reason (this machine, not run.sh; rerun)"
  show_output "$2"
  INVALID=1
  return 0
}

ST=$(mktemp -d /var/tmp/aa2-hypfuzz-selftest.XXXXXX)
BG_PID=''
MEM_WRITER=''
finish() {
  if [ -n "$BG_PID" ] && kill -0 "$BG_PID" 2>/dev/null; then kill -TERM "$BG_PID"; fi
  if [ -n "$MEM_WRITER" ]; then kill -TERM "$MEM_WRITER" 2>/dev/null; fi
  if [ "$KEEP" -eq 1 ]; then echo "kept $ST"; else rm -rf -- "$ST"; fi
}
trap finish EXIT

work_dirs() { find /var/tmp -maxdepth 1 -name 'aa2-hypfuzz-work.*' -newer "$ST/stamp" 2>/dev/null | sort; }
meta() { python3 -c 'import json,sys; print(json.load(open(sys.argv[1])).get(sys.argv[2], ""))' "$1/meta.json" "$2" 2>&1; }
group_size() {
  # Members of process group $1; an empty or non-numeric id counts as none
  # (pgid 0 would match the kernel's threads).
  case "$1" in ''|*[!0-9]*|0) echo 0; return ;; esac
  ps -e -o pgid= | awk -v p="$1" '$1 == p { n++ } END { print n + 0 }'
}

make_repo() {
  # make_repo DIR: a git repository with the real shared Hypothesis profile.
  mkdir -p "$1/app/tests"
  : > "$1/app/tests/__init__.py"
  cp -- "$TOOL_REPO/app/tests/hypothesis_profile.py" "$1/app/tests/"
}
commit_repo() {
  git -C "$1" init -q
  git -C "$1" add -A
  git -C "$1" -c user.name=selftest -c user.email=selftest@example.invalid commit -qm planted
}

REPO="$ST/repo"
make_repo "$REPO"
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
commit_repo "$REPO"

# A repository whose only property never reaches its test body: the strategy
# rejects every value, so a fuzz run executes no example at all.
NEVER="$ST/never"
make_repo "$NEVER"
cat > "$NEVER/app/tests/test_property_never.py" <<'PY'
import unittest

from tests import hypothesis_profile  # noqa: F401 - loads the shared profile
from hypothesis import given, strategies as st


class NeverTests(unittest.TestCase):
    @given(st.integers().filter(lambda value: False))
    def test_never_runs(self, value):
        raise AssertionError("unreachable")
PY
commit_repo "$NEVER"
touch "$ST/stamp"

wait_for_fuzz() {
  # wait_for_fuzz OUT [SETTLE]: until the fuzz parent has collected, then SETTLE
  # seconds (default 8) so its workers have run examples.
  # Stops waiting at once if run.sh ($BG_PID) has exited.
  local end=$((SECONDS + 120))
  until [ -s "$1/fuzz.pid" ] || [ "$SECONDS" -ge "$end" ] || ! kill -0 "$BG_PID" 2>/dev/null; do sleep 1; done
  until grep -q 'to fuzz' "$1/fuzz.log" 2>/dev/null || [ "$SECONDS" -ge "$end" ] \
    || ! kill -0 "$BG_PID" 2>/dev/null; do sleep 1; done
  local settle=$((SECONDS + ${2:-8}))
  until [ "$SECONDS" -ge "$settle" ]; do sleep 1; done
}

check_stopped_run() {
  # check_stopped_run LABEL OUT FUZZ_PID RC EXPECTED_RC
  local label=$1 out=$2 fuzz_pid=$3 rc=$4 want=$5
  [ "$rc" -eq "$want" ] && pass "$label: run.sh exited $rc" || fail "$label: run.sh exited $rc, expected $want"
  if [ -n "$fuzz_pid" ] && [ "$(group_size "$fuzz_pid")" -eq 0 ]; then
    pass "$label: fuzz process group $fuzz_pid is gone"
  else
    fail "$label: fuzz process group ${fuzz_pid:-unknown} still alive or never started"
  fi
  if [ -z "$(work_dirs)" ]; then
    pass "$label: no scratch tree left"
  else
    fail "$label: scratch trees left: $(work_dirs)"
  fi
  if [ -f "$out/db.tar.gz" ] && [ ! -e "$out/db" ] && tar -tzf "$out/db.tar.gz" >/dev/null 2>&1; then
    pass "$label: example database packed ($(du -k "$out/db.tar.gz" | cut -f1) KB), db/ removed"
  else
    fail "$label: example database not packed"
  fi
}

echo "== memory stop"
case_start
# Verify selftest's own memory reading against a fixed fake meminfo (MemFree: 0,
# MemAvailable: 16 GB) before relying on it in invalid_if_env.
FIXED_MEM="$ST/fixed-meminfo"
printf 'MemTotal: 999999999 kB\nMemFree: 0 kB\nMemAvailable: 16777216 kB\n' > "$FIXED_MEM"
self_fixed=$(MEMINFO="$FIXED_MEM"; self_avail_gb)
if [ "$self_fixed" = 16 ]; then
  pass "selftest memory reading returned 16 GB on fixed meminfo"
else
  fail "selftest memory reading returned '${self_fixed:-empty}' GB on fixed 16 GB meminfo"
fi
# Verify run.sh's avail_gb stops at the first MemAvailable line (13, not 1316).
DUP_MEM="$ST/dup-meminfo"
printf 'MemTotal: 999999999 kB\nMemFree: 0 kB\nMemAvailable: 13631488 kB\nMemAvailable: 16777216 kB\n' > "$DUP_MEM"
env -u AA2_HYPFUZZ_MIN_AVAIL_GB AA2_HYPFUZZ_MEMINFO="$DUP_MEM" "$RUN" fuzz --repo "$REPO" --ref nonexistent-ref --budget 5 --procs 1 --out "$ST/dup-mem" > "$ST/dup-mem.out" 2>&1
dup_rc=$?
if [ "$dup_rc" -eq 2 ] && grep -q 'only 13 GB available; need 14' "$ST/dup-mem.out"; then
  pass "memory stop: avail_gb read first MemAvailable line (13 GB) on duplicate-line meminfo"
else
  fail "memory stop: avail_gb duplicate-line check rc=$dup_rc"
  show_output "$ST/dup-mem.out"
fi
# Run before the first real fuzz run so run.sh's memory code and default 14 GB
# floor are tested with known values (16 GB -> 13 GB, MemFree: 0) before any
# real INVALID is trusted. Unset AA2_HYPFUZZ_MIN_AVAIL_GB so run.sh uses its own
# default floor.
# The fake meminfo is a FIFO: each read by run.sh waits for this writer, which
# logs the time of every read, so the poll interval is measured, not inferred.
# After the drop it emits two MemAvailable lines (13 GB, then 16 GB) so
# stop_avail_kb must also stop at the first match.
FAKE="$ST/meminfo"
mkfifo "$FAKE"
echo 16777216 > "$ST/memvalue"
(
  trap '' PIPE
  while :; do
    exec 3> "$FAKE" || exit 0
    mem_val=$(cat "$ST/memvalue")
    if [ "$mem_val" = 13631488 ]; then
      printf 'MemTotal: 999999999 kB\nMemFree: 0 kB\nMemAvailable: %s kB\nMemAvailable: 16777216 kB\n' "$mem_val" >&3 2>/dev/null || true
    else
      printf 'MemTotal: 999999999 kB\nMemFree: 0 kB\nMemAvailable: %s kB\n' "$mem_val" >&3 2>/dev/null || true
    fi
    exec 3>&-
    date +%s.%N >> "$ST/memreads"
    sleep 0.05
  done
) &
MEM_WRITER=$!
OUTM="$ST/mem"
env -u AA2_HYPFUZZ_MIN_AVAIL_GB AA2_HYPFUZZ_MEMINFO="$FAKE" "$RUN" fuzz --repo "$REPO" --budget 60 --procs 1 --out "$OUTM" > "$ST/mem.out" 2>&1 &
BG_PID=$!
wait_for_fuzz "$OUTM" 0
window=$(date +%s.%N)
if kill -0 "$BG_PID" 2>/dev/null; then
  sleep 8
fi
fuzz_pid=$(cat "$OUTM/fuzz.pid" 2>/dev/null || true)
changed=$(date +%s.%N)
echo 13631488 > "$ST/memvalue.new" && mv -f -- "$ST/memvalue.new" "$ST/memvalue"
polls=$(awk -v a="$window" -v b="$changed" '$1 >= a && $1 <= b { if (n++) { d = $1 - last; if (d > max) max = d } last = $1 }
  END { printf "%d %.2f", n + 0, max + 0 }' "$ST/memreads" 2>/dev/null || echo "0 0.00")
end=$((SECONDS + 120))
until [ -n "$(meta "$OUTM" fuzz_end_epoch 2>/dev/null)" ] || ! kill -0 "$BG_PID" 2>/dev/null || [ "$SECONDS" -ge "$end" ]; do sleep 0.2; done
gone_after=''
until [ "$(group_size "${fuzz_pid:-0}")" -eq 0 ] || [ "$SECONDS" -ge "$end" ]; do sleep 0.1; done
gone_after=$(awk -v a="$changed" -v b="$(date +%s.%N)" 'BEGIN { printf "%.1f", b - a }')
end=$((SECONDS + 180))
while kill -0 "$BG_PID" 2>/dev/null && [ "$SECONDS" -lt "$end" ]; do sleep 1; done
wait "$BG_PID"
rc=$?
BG_PID=''
kill -TERM "$MEM_WRITER" 2>/dev/null; wait "$MEM_WRITER" 2>/dev/null; MEM_WRITER=''
if grep -qE 'error: uv is required' "$ST/mem.out" 2>/dev/null && invalid_if_env memory "$ST/mem.out"; then
  echo "SELFTEST INVALID: uv is not installed on this machine; install uv and rerun"
  exit 4
fi
echo "memory polls in the 8 s before the drop: ${polls% *}, longest interval ${polls#* } s"
if [ "${polls% *}" -ge 5 ] && awk -v m="${polls#* }" 'BEGIN { exit !(m <= 2) }'; then
  pass "memory check polled ${polls% *} times in 8 s, at most ${polls#* } s apart"
else
  fail "memory check polled ${polls% *} times in 8 s, longest interval ${polls#* } s (limit 2 s)"
fi
grep -h 'available memory\|stopped process group' "$ST/mem.out" || true
detected=$(meta "$OUTM" fuzz_detected_epoch)
ended=$(meta "$OUTM" fuzz_end_epoch)
# The loop checks every second: detection within 2 s, the group stopped within 5 s.
latency=$(awk -v a="$changed" -v d="${detected:-0}" -v e="${ended:-0}" \
  'BEGIN { if (d < a || e < a) print "early"; else if (d - a > 2) printf "slow %.1f %.1f", d - a, e - a; else printf "%.1f %.1f", d - a, e - a }')
echo "memory stop: detected and stopped after: $latency s; group gone after ${gone_after} s (from the change)"
if grep -q 'stopped early at .* available memory fell below 14 GB' "$OUTM/meta.json" 2>/dev/null \
    && [ "$latency" != early ] && [ "${latency#slow}" = "$latency" ] && awk -v l="${latency#* }" 'BEGIN { exit !(l <= 5) }'; then
  pass "memory stop acted ${latency#* }s after memory fell, not before"
else
  fail "memory stop: latency '$latency', meta: $(meta "$OUTM" fuzz_stop)"
fi
if [ "$(meta "$OUTM" meminfo)" = "$FAKE" ]; then
  pass "memory stop: non-default meminfo path recorded in meta.json"
else
  fail "memory stop: meta.json meminfo='$(meta "$OUTM" meminfo)', expected '$FAKE'"
fi
stop_kb=$(meta "$OUTM" fuzz_mem_avail_kb)
if [ "$stop_kb" = 13631488 ]; then
  pass "memory stop: stop_avail_kb read first MemAvailable line (13631488 kB)"
else
  fail "memory stop: fuzz_mem_avail_kb='${stop_kb:-empty}', expected 13631488"
fi
# A genuine mid-run low-memory stop (13 GB) that recovers to 16 GB before
# selftest reads memory must be classified INVALID (with reason), not FAIL.
rec_out=$(
  FLOOR=14; MEMINFO="$FIXED_MEM"; FAILED=0; FAILS=0; INVALID=0
  show_output() { :; }
  invalid_if_env recovery "$ST/mem.out" "$OUTM"
  printf 'RET=%d FAILED=%d INVALID=%d\n' "$?" "$FAILED" "$INVALID"
)
if echo "$rec_out" | grep -q 'RET=0 FAILED=0 INVALID=1' \
    && echo "$rec_out" | grep -q 'memory recovered to 16 GB after run.sh saw 13 GB'; then
  pass "memory stop: recovered mid-run low-memory stop is INVALID with reason, not FAIL"
else
  fail "memory stop: recovery check unexpected: $rec_out"
fi
check_stopped_run memory "$OUTM" "$fuzz_pid" "$rc" 0
case_end "$ST/mem.out"

echo "== fuzz (${BUDGET}s)"
OUT="$ST/run1"
"$RUN" fuzz --repo "$REPO" --budget "$BUDGET" --procs 1 --out "$OUT" > "$ST/fuzz1.out" 2>&1
rc=$?
if invalid_if_env fuzz "$ST/fuzz1.out" "$OUT"; then
  # Every check up to the process limit reads this run.
  if [ "$FAILED" -ne 0 ]; then
    echo "SELFTEST FAILED (an earlier check failed before fuzz was INVALID)"
    exit 1
  fi
  echo "SELFTEST INVALID: the first fuzz run was refused or stopped by this machine; rerun"
  exit 4
fi
cat "$ST/fuzz1.out"
[ "$rc" -eq 0 ] || fail "fuzz exited $rc"

meta_mode=$(stat -c '%a' "$OUT/meta.json" 2>/dev/null || true)
want_mode=$(python3 -c 'import os; u = os.umask(0); os.umask(u); print(f"{0o666 & ~u:o}")')
if [ "$meta_mode" = "$want_mode" ]; then
  pass "meta.json mode is $meta_mode (matches umask)"
else
  fail "meta.json mode is ${meta_mode:-missing}, expected $want_mode"
fi
UMASK_OUT="$ST/umask077"
( umask 077; exec "$RUN" fuzz --procs 1 --out "$UMASK_OUT" --repo "$REPO" --budget 30 -- tests/test_plain.py ) > "$ST/umask077.out" 2>&1
umask_rc=$?
if invalid_if_env umask077 "$ST/umask077.out" "$UMASK_OUT"; then
  :
else
  umask_mode=$(stat -c '%a' "$UMASK_OUT/meta.json" 2>/dev/null || true)
  if [ "$umask_rc" -eq 3 ] && [ "$umask_mode" = 600 ]; then
    pass "new meta.json mode is 600 under umask 077"
  else
    fail "umask 077: rc=$umask_rc, meta.json mode=${umask_mode:-missing}, expected 600"
    show_output "$ST/umask077.out"
  fi
fi
if [ "$MEMINFO" = "/proc/meminfo" ]; then
  if [ -z "$(meta "$OUT" meminfo)" ]; then
    pass "default /proc/meminfo is not recorded in meta.json"
  else
    fail "unexpected meminfo in meta.json: $(meta "$OUT" meminfo)"
  fi
fi

modules=$(meta "$OUT" modules)
ran=$(meta "$OUT" fuzz_tests_ran)
# Two property tests: test_planted_sum_bound and test_utf8_round_trip.
if [ "$modules" = "['tests/test_property_planted.py']" ] && [ "$ran" = 2 ]; then
  pass "only the hypothesis module was selected; $ran test(s) ran examples"
else
  fail "selected modules: $modules; tests that ran examples: $ran"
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
recorded=$(find "$(dirname "${report:-$OUT/none/x}")/examples" -name '*.json' 2>/dev/null | wc -l)
if [ "$recorded" -eq 1 ]; then
  pass "exactly one example recorded for the failing test"
else
  fail "$recorded examples recorded for one failing test"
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

echo "== replay of an empty database"
EMPTY="$ST/empty"
mkdir -p "$EMPTY/db"
\cp -f -- "$OUT/meta.json" "$EMPTY/meta.json"
tar -czf "$EMPTY/db.tar.gz" -C "$EMPTY" db && rm -rf -- "$EMPTY/db"
"$RUN" replay "$EMPTY" > "$ST/replay_empty.out" 2>&1
rc=$?
empty_report=$(find "$EMPTY" -name report.md | head -n 1)
if [ "$rc" -eq 0 ] && [ -n "$empty_report" ] && grep -q '0 passed, 0 failed or errored' "$empty_report" \
    && grep -q 'No failures replayed' "$empty_report"; then
  pass "replay of an empty database generated nothing (0 passed, 0 failed)"
else
  fail "empty-database replay rc=$rc"; cat "$ST/replay_empty.out"; [ -n "$empty_report" ] && cat "$empty_report"
fi
if [ -z "$(work_dirs)" ]; then
  pass "no scratch tree left after normal exit"
else
  fail "scratch trees left: $(work_dirs)"
fi

incomplete_case() {
  # incomplete_case NAME EXPECTED_REASON_REGEX run.sh-fuzz-args...
  local name=$1 reason=$2 out="$ST/inc-$1" rc; shift 2
  "$RUN" fuzz --procs 1 --out "$out" "$@" > "$ST/inc-$name.out" 2>&1
  rc=$?
  invalid_if_env "$name" "$ST/inc-$name.out" "$out" && return
  local rep
  rep=$(find "$out" -name report.md 2>/dev/null | head -n 1)
  if [ "$rc" -eq 3 ] && [ -n "$rep" ] && grep -q '^\*\*Run incomplete:\*\*' "$rep" \
      && grep -qE "$reason" "$rep" && ! grep -q 'No failures replayed' "$rep"; then
    pass "$name: exit 3, report says Run incomplete"
  else
    fail "$name: rc=$rc"; cat "$ST/inc-$name.out"; [ -n "$rep" ] && cat "$rep"
  fi
}
echo "== runs that fuzz nothing"
incomplete_case mistyped-module 'exited by itself with rc' --repo "$REPO" --budget 30 -- tests/test_property_plantd.py
incomplete_case no-hypothesis-test 'exited by itself with rc' --repo "$REPO" --budget 30 -- tests/test_plain.py
incomplete_case no-example-run 'no test ran a single fuzz example' --repo "$NEVER" --budget 15

echo "== process limit"
"$RUN" fuzz --repo "$REPO" --budget 5 --procs 3 --out "$ST/procs3" > "$ST/procs3.out" 2>&1
rc=$?
if [ "$rc" -eq 2 ] && grep -q -- '--procs must be 1\.\.2' "$ST/procs3.out" && [ ! -e "$ST/procs3" ]; then
  pass "--procs 3 refused (rc 2)"
else
  fail "--procs 3 not refused: rc=$rc"; show_output "$ST/procs3.out"
fi
before=$(sha256sum < "$OUT/db.tar.gz")
"$RUN" fuzz --repo "$REPO" --budget 5 --procs 1 --out "$OUT" > "$ST/reuse.out" 2>&1
rc=$?
if invalid_if_env reuse-archive "$ST/reuse.out"; then
  :
elif [ "$rc" -eq 2 ] && grep -q 'already holds an example database' "$ST/reuse.out" \
    && [ "$(sha256sum < "$OUT/db.tar.gz")" = "$before" ] && [ ! -e "$OUT/db" ]; then
  pass "an --out that already holds a database is refused (rc 2), its archive untouched"
else
  fail "reused --out not refused: rc=$rc"; show_output "$ST/reuse.out"
fi
# An --out with only db/ (an earlier run stopped before its pack): reusing it
# would mix that run's examples into this one's.
REUSE_DB="$ST/reuse-db"
mkdir -p "$REUSE_DB/db/0123456789abcdef"
echo planted > "$REUSE_DB/db/0123456789abcdef/value"
before=$(cd "$REUSE_DB" && find . -print0 | sort -z | xargs -0 sha256sum 2>/dev/null; find "$REUSE_DB" | sort)
"$RUN" fuzz --repo "$REPO" --budget 5 --procs 1 --out "$REUSE_DB" > "$ST/reuse-db.out" 2>&1
rc=$?
after=$(cd "$REUSE_DB" && find . -print0 | sort -z | xargs -0 sha256sum 2>/dev/null; find "$REUSE_DB" | sort)
if invalid_if_env reuse-db "$ST/reuse-db.out"; then
  :
elif [ "$rc" -eq 2 ] && grep -q 'already holds an example database' "$ST/reuse-db.out" \
    && [ "$after" = "$before" ] && [ ! -e "$REUSE_DB/db.tar.gz" ]; then
  pass "an --out that holds only db/ is refused (rc 2), db/ untouched"
else
  fail "reused --out with only db/ not refused: rc=$rc"; show_output "$ST/reuse-db.out"
fi

signal_case() {
  # signal_case LABEL PROCS SIGNAL [SECOND_SIGNAL]
  local label=$1 procs=$2 sig=$3 second=${4:-} out="$ST/sig-$1" rc fuzz_pid size
  case_start
  "$RUN" fuzz --repo "$REPO" --budget 600 --procs "$procs" --out "$out" > "$ST/sig-$label.out" 2>&1 &
  BG_PID=$!
  wait_for_fuzz "$out"
  fuzz_pid=$(cat "$out/fuzz.pid" 2>/dev/null || true)
  if [ -z "$fuzz_pid" ]; then
    kill -TERM "$BG_PID" 2>/dev/null || true
    wait "$BG_PID" 2>/dev/null
    BG_PID=''
    invalid_if_env "$label" "$ST/sig-$label.out" "$out" && return
    fail "$label: run.sh never started fuzzing"
    show_output "$ST/sig-$label.out"
    return
  fi
  size=$(group_size "$fuzz_pid")
  echo "fuzz group at --procs $procs: $size process(es)"
  ps -e -o pid=,pgid=,comm= | awk -v p="${fuzz_pid:-0}" '$2 == p'
  kill "-$sig" "$BG_PID"
  if [ -n "$second" ]; then
    local end=$((SECONDS + 30))
    until grep -q 'interrupted; cleaning up' "$ST/sig-$label.out" || [ "$SECONDS" -ge "$end" ]; do sleep 0.1; done
    kill "-$second" "$BG_PID" 2>/dev/null || true
  fi
  local end=$((SECONDS + 120))
  while kill -0 "$BG_PID" 2>/dev/null && [ "$SECONDS" -lt "$end" ]; do sleep 1; done
  if kill -0 "$BG_PID" 2>/dev/null; then
    fail "$label: run.sh still running 120s after SIG$sig"
    # Stop it and its fuzz group hard so a signal-ignoring run.sh cannot outlive the case.
    [ -n "$fuzz_pid" ] && kill -KILL -- "-$fuzz_pid" 2>/dev/null || true
    kill -KILL "$BG_PID" 2>/dev/null || true
    wait "$BG_PID" 2>/dev/null
    BG_PID=''
    show_output "$ST/sig-$label.out"
    return
  fi
  wait "$BG_PID"
  rc=$?
  BG_PID=''
  # Judged only now: a memory stop before the count empties the group.
  invalid_if_env "$label" "$ST/sig-$label.out" "$out" && return
  if [ "$size" -ge 1 ] && [ "$size" -le 4 ]; then
    pass "$label: $size processes in the fuzz group at --procs $procs (limit 4)"
  else
    fail "$label: $size processes in the fuzz group at --procs $procs (limit 4)"
  fi
  check_stopped_run "$label" "$out" "$fuzz_pid" "$rc" 130
  if grep -q 'interrupted by a signal' "$out/meta.json"; then
    pass "$label: meta.json records the interruption"
  else
    fail "$label: meta.json does not record the interruption"
  fi
  grep -h 'stopped process group' "$ST/sig-$label.out" || true
  case_end "$ST/sig-$label.out"
}

echo "== SIGTERM during fuzz"
signal_case term 2 TERM
echo "== SIGINT during fuzz"
# Job control, so the background run.sh does not start with SIGINT ignored.
set -m
signal_case int 1 INT
set +m
echo "== second SIGTERM during cleanup"
signal_case term-twice 1 TERM TERM

pad() {
  # pad DIR: 100,000 empty files under DIR/zzpadding, so deleting DIR takes long
  # enough for a signal to land during the delete.
  python3 - "$1/zzpadding" <<'PYPAD'
import os, sys
for i in range(1000):
    d = os.path.join(sys.argv[1], f"{i:04d}")
    os.makedirs(d, exist_ok=True)
    for j in range(100):
        open(os.path.join(d, f"{j:03d}"), "wb").close()
PYPAD
}
wait_for_child() {
  # wait_for_child PID NAME: until PID runs a NAME child (or exits, or 300 s pass).
  local end=$((SECONDS + 300))
  until ps -o comm= --ppid "$1" | grep -qx "$2" || ! kill -0 "$1" 2>/dev/null || [ "$SECONDS" -ge "$end" ]; do sleep 0.05; done
  ps -o comm= --ppid "$1" | grep -qx "$2"
}
ctrl_c_case() {
  # ctrl_c_case LABEL WHAT: Ctrl-C (INT to run.sh's whole process group) during
  # the normal pack's "tar" of db/, its delete of "db", or the delete of the
  # scratch tree ("work") in the cleanup after a normal exit. Each is padded so
  # the signal lands inside it.
  local label=$1 what=$2 out="$ST/ctrlc-$1" rc pg work in_window=0 early=0
  case_start
  set -m
  "$RUN" fuzz --repo "$REPO" --budget 25 --procs 1 --out "$out" > "$ST/ctrlc-$label.out" 2>&1 &
  BG_PID=$!
  set +m
  pg=$(ps -o pgid= -p "$BG_PID" | tr -d ' ')
  wait_for_fuzz "$out" 0
  work=$(work_dirs | head -n 1)
  if ! kill -0 "$BG_PID" 2>/dev/null; then
    :  # run.sh already exited (refused, or stopped early): judged below.
  elif [ "$what" != work ]; then
    pad "$out/db"
    # Empty files tar in about a second; 100 MB that gzip cannot shrink takes
    # several, so the signal reliably lands while tar runs.
    [ "$what" = tar ] && head -c 100000000 /dev/urandom > "$out/db/zzpadding/random.bin"
    [ -e "$out/db.tar.gz" ] && early=1
  else
    pad "$work"
    local end=$((SECONDS + 300))
    until [ -n "$(find "$out" -name report.md 2>/dev/null)" ] || ! kill -0 "$BG_PID" 2>/dev/null || [ "$SECONDS" -ge "$end" ]; do sleep 0.2; done
  fi
  local child=rm
  [ "$what" = tar ] && child=tar
  if kill -0 "$BG_PID" 2>/dev/null && wait_for_child "$BG_PID" "$child"; then
    [ "$what" = tar ] || sleep 0.1
    if [ "$what" = tar ]; then
      ps -o comm= --ppid "$BG_PID" | grep -qx tar && [ ! -e "$out/db.tar.gz" ] && in_window=1
    elif [ "$what" = db ]; then
      [ -f "$out/db.tar.gz" ] && [ -d "$out/db" ] && in_window=1
    else
      [ -n "$(find "$out" -name report.md)" ] && [ -d "$work" ] && in_window=1
    fi
  fi
  kill -INT -- "-$pg" 2>/dev/null
  wait "$BG_PID"
  rc=$?
  BG_PID=''
  if invalid_if_env "$label" "$ST/ctrlc-$label.out" "$out"; then
    rm -rf -- $(work_dirs)
    return
  fi
  [ "$early" -eq 1 ] && fail "$label: the budget ended before the padding was in place"
  if [ "$in_window" -eq 1 ]; then
    pass "$label: the signal landed inside its window ($what)"
  else
    fail "$label: the signal missed its window ($what); nothing was tested"
  fi
  local padded
  padded=$(tar -tzf "$out/db.tar.gz" 2>/dev/null | grep -c 'zzpadding/[0-9]*/[0-9]')
  if [ "$what" != work ]; then
    local keys stop='"fuzz_stop": "budget reached"'
    # Stopped before the archive was in place: packed again, and recorded.
    [ "$what" = tar ] && stop='"fuzz_stop": "interrupted by a signal'
    keys=$(tar -tzf "$out/db.tar.gz" 2>/dev/null | awk -F/ 'NF >= 3 && $2 != "zzpadding" { print $2 }' | sort -u | wc -l)
    if [ "$rc" -eq 130 ] && [ "$padded" -eq 100000 ] && [ "$keys" -ge 1 ] && [ ! -e "$out/db" ] \
        && [ ! -e "$out/db.tar.gz.part" ] && grep -q "$stop" "$out/meta.json"; then
      pass "$label: rc 130, a complete archive ($padded padding files, $keys keys), stop: $(meta "$out" fuzz_stop)"
    else
      fail "$label: rc=$rc, archive holds $padded of 100000 padding files and $keys keys; stop: $(meta "$out" fuzz_stop)"
    fi
  else
    if [ "$rc" -eq 0 ] && [ "$padded" -eq 0 ] && tar -tzf "$out/db.tar.gz" > /dev/null 2>&1 && [ ! -e "$out/db" ]; then
      pass "$label: the signal was ignored: rc 0, database packed"
    else
      fail "$label: rc=$rc after a signal during the normal-exit cleanup"
    fi
  fi
  if [ -z "$(work_dirs)" ]; then
    pass "$label: no scratch tree left"
  else
    fail "$label: scratch trees left: $(work_dirs)"
    rm -rf -- $(work_dirs)
  fi
  case_end "$ST/ctrlc-$label.out"
}
echo "== Ctrl-C while the normal pack writes the archive"
ctrl_c_case tar tar
echo "== Ctrl-C while the normal pack deletes db/"
ctrl_c_case pack db
echo "== Ctrl-C during the cleanup after a normal exit"
ctrl_c_case exit work

echo "== a tar failure in the normal pack"
packfail_case() {
  # A file tar cannot read, planted in db/ while the run fuzzes, makes the
  # normal pack's tar fail. No signal is sent.
  local out="$ST/packfail" rc keys meta_mode
  case_start
  "$RUN" fuzz --repo "$REPO" --budget 20 --procs 1 --out "$out" > "$ST/packfail.out" 2>&1 &
  BG_PID=$!
  wait_for_fuzz "$out" 0
  if [ -d "$out/db" ] && [ ! -e "$out/db.tar.gz" ]; then
    [ -f "$out/meta.json" ] && chmod 640 "$out/meta.json"
    mkdir -p "$out/db/zzunreadable"
    echo planted > "$out/db/zzunreadable/value"
    chmod 000 "$out/db/zzunreadable/value"
  fi
  wait "$BG_PID"
  rc=$?
  BG_PID=''
  [ -e "$out/db/zzunreadable/value" ] && chmod 600 "$out/db/zzunreadable/value"
  invalid_if_env packfail "$ST/packfail.out" "$out" && return
  meta_mode=$(stat -c '%a' "$out/meta.json" 2>/dev/null || true)
  if [ "$meta_mode" = 640 ]; then
    pass "packfail: existing meta.json kept mode 640 across later writes"
  else
    fail "packfail: meta.json mode=${meta_mode:-missing}, expected 640"
  fi
  keys=$(find "$out/db" -mindepth 1 -maxdepth 1 -type d ! -name zzunreadable 2>/dev/null | wc -l)
  if [ "$rc" -eq 2 ] && grep -q 'could not pack' "$ST/packfail.out" \
      && [ ! -e "$out/db.tar.gz" ] && [ ! -e "$out/db.tar.gz.part" ] \
      && [ -f "$out/db/zzunreadable/value" ] && [ "$keys" -ge 1 ] \
      && [ "$(meta "$out" fuzz_stop)" = "budget reached" ] && grep -q '"pack": "failed' "$out/meta.json"; then
    pass "packfail: rc 2, no archive or .part, db/ kept ($keys keys), stop: budget reached, pack recorded as failed"
  else
    fail "packfail: rc=$rc, archive: $(ls "$out" | grep -c '^db\.tar\.gz'), db/ keys $keys, stop: $(meta "$out" fuzz_stop), pack: $(meta "$out" pack)"
  fi
  if [ -z "$(work_dirs)" ]; then
    pass "packfail: no scratch tree left"
  else
    fail "packfail: scratch trees left: $(work_dirs)"
    rm -rf -- $(work_dirs)
  fi
  case_end "$ST/packfail.out"
}
packfail_case

echo "== a tar failure during signal cleanup"
cleanup_packfail_case() {
  # A signal during fuzzing plus a file tar cannot read in db/ makes cleanup's
  # own pack fail. Expect rc 130, interrupted stop reason, pack: failed, db/ kept.
  local out="$ST/sig-packfail" rc keys fuzz_pid
  case_start
  "$RUN" fuzz --repo "$REPO" --budget 600 --procs 1 --out "$out" > "$ST/sig-packfail.out" 2>&1 &
  BG_PID=$!
  wait_for_fuzz "$out"
  fuzz_pid=$(cat "$out/fuzz.pid" 2>/dev/null || true)
  if [ -z "$fuzz_pid" ]; then
    kill -TERM "$BG_PID" 2>/dev/null || true
    wait "$BG_PID" 2>/dev/null
    BG_PID=''
    invalid_if_env sig-packfail "$ST/sig-packfail.out" "$out" && return
    fail "sig-packfail: run.sh never started fuzzing"
    show_output "$ST/sig-packfail.out"
    return
  fi
  mkdir -p "$out/db/zzunreadable"
  echo planted > "$out/db/zzunreadable/value"
  chmod 000 "$out/db/zzunreadable/value"
  kill -TERM "$BG_PID"
  local end=$((SECONDS + 120))
  while kill -0 "$BG_PID" 2>/dev/null && [ "$SECONDS" -lt "$end" ]; do sleep 1; done
  if kill -0 "$BG_PID" 2>/dev/null; then
    fail "sig-packfail: run.sh still running 120s after SIGTERM"
    [ -n "$fuzz_pid" ] && kill -KILL -- "-$fuzz_pid" 2>/dev/null || true
    kill -KILL "$BG_PID" 2>/dev/null || true
    wait "$BG_PID" 2>/dev/null
    BG_PID=''
    [ -e "$out/db/zzunreadable/value" ] && chmod 600 "$out/db/zzunreadable/value"
    show_output "$ST/sig-packfail.out"
    return
  fi
  wait "$BG_PID"
  rc=$?
  BG_PID=''
  [ -e "$out/db/zzunreadable/value" ] && chmod 600 "$out/db/zzunreadable/value"
  invalid_if_env sig-packfail "$ST/sig-packfail.out" "$out" && return
  keys=$(find "$out/db" -mindepth 1 -maxdepth 1 -type d ! -name zzunreadable 2>/dev/null | wc -l)
  if [ "$rc" -eq 130 ] && [ "$(group_size "$fuzz_pid")" -eq 0 ] \
      && grep -q 'could not pack' "$ST/sig-packfail.out" \
      && [ ! -e "$out/db.tar.gz" ] && [ ! -e "$out/db.tar.gz.part" ] \
      && [ -f "$out/db/zzunreadable/value" ] && [ "$keys" -ge 1 ] \
      && grep -q 'interrupted by a signal' "$out/meta.json" \
      && grep -q '"pack": "failed' "$out/meta.json"; then
    pass "sig-packfail: rc 130, group gone, no archive or .part, db/ kept ($keys keys), stop: interrupted, pack: failed"
  else
    fail "sig-packfail: rc=$rc, group=$(group_size "$fuzz_pid"), archive=$(ls "$out" 2>/dev/null | grep -c '^db\.tar\.gz'), db/ keys=$keys, stop=$(meta "$out" fuzz_stop), pack=$(meta "$out" pack)"
  fi
  if [ -z "$(work_dirs)" ]; then
    pass "sig-packfail: no scratch tree left"
  else
    fail "sig-packfail: scratch trees left: $(work_dirs)"
    rm -rf -- $(work_dirs)
  fi
  case_end "$ST/sig-packfail.out"
}
cleanup_packfail_case

echo "== a full disk during the normal pack"
full_disk_packfail_case() {
  # Under a 64 KB file-size limit (ulimit -f 64, 1024-byte blocks in bash),
  # tar fails when packing a 100 KB random file in db/, and the pack-failure
  # write_json fails when meta.json is already within ~18 bytes of 64 KB.
  # Expect exit 2 (not 1 via set -e), no archive/.part/.meta.*.tmp, db/ kept,
  # and meta.json still valid JSON (not truncated by write_json).
  local out="$ST/full-disk" rc keys fuzz_pid
  case_start
  ( ulimit -f 64; exec "$RUN" fuzz --repo "$REPO" --budget 15 --procs 1 --out "$out" ) > "$ST/full-disk.out" 2>&1 &
  BG_PID=$!
  wait_for_fuzz "$out" 0
  fuzz_pid=$(cat "$out/fuzz.pid" 2>/dev/null || true)
  if [ -n "$fuzz_pid" ] && [ -d "$out/db" ] && [ ! -e "$out/db.tar.gz" ] \
      && [ -f "$out/meta.json" ] && [ -f "$OUT/meta.json" ]; then
    head -c 100000 /dev/urandom > "$out/db/zzpad.bin"
    python3 - "$OUT/meta.json" "$out/meta.json" <<'PY'
import json, os, sys
ref = json.load(open(sys.argv[1], encoding="utf-8"))
cur = json.load(open(sys.argv[2], encoding="utf-8"))
end_keys = ("fuzz_end", "fuzz_end_epoch", "fuzz_detected_epoch", "fuzz_stop",
            "fuzz_stop_s", "fuzz_rc", "fuzz_tests_ran", "fuzz_collected")
sim = dict(cur)
for k in end_keys:
    if k in ref:
        sim[k] = ref[k]
sim["zzpad"] = ""
with_empty = len(json.dumps(sim, indent=2, ensure_ascii=False).encode("utf-8"))
cur["zzpad"] = "x" * max(0, 65536 - 18 - with_empty)
tmp = sys.argv[2] + ".pad"
with open(tmp, "w", encoding="utf-8") as handle:
    json.dump(cur, handle, indent=2, ensure_ascii=False)
os.replace(tmp, sys.argv[2])
PY
  fi
  wait "$BG_PID"
  rc=$?
  BG_PID=''
  invalid_if_env full-disk "$ST/full-disk.out" "$out" && return
  keys=$(find "$out/db" -mindepth 1 -maxdepth 1 -type d 2>/dev/null | wc -l)
  local meta_ok=0 tmp_left
  if python3 -c 'import json,sys; d=json.load(open(sys.argv[1],encoding="utf-8")); assert d.get("fuzz_stop")=="budget reached" and "pack" not in d' "$out/meta.json" 2>/dev/null; then
    meta_ok=1
  fi
  tmp_left=$(find "$out" -maxdepth 1 -name '.meta.*.tmp' 2>/dev/null | wc -l)
  if [ "$rc" -eq 2 ] && grep -q 'could not pack' "$ST/full-disk.out" \
      && [ ! -e "$out/db.tar.gz" ] && [ ! -e "$out/db.tar.gz.part" ] \
      && [ "$tmp_left" -eq 0 ] && [ "$keys" -ge 1 ] && [ "$meta_ok" -eq 1 ]; then
    pass "full-disk: rc 2, no archive/.part/tmp, db/ kept ($keys keys), meta.json intact and valid JSON"
  else
    fail "full-disk: rc=$rc, archive=$(ls "$out" 2>/dev/null | grep -c '^db\.tar\.gz'), tmp=$tmp_left, db/ keys=$keys, meta_ok=$meta_ok, stop=$(meta "$out" fuzz_stop)"
  fi
  if [ -z "$(work_dirs)" ]; then
    pass "full-disk: no scratch tree left"
  else
    fail "full-disk: scratch trees left: $(work_dirs)"
    rm -rf -- $(work_dirs)
  fi
  case_end "$ST/full-disk.out"
}
full_disk_packfail_case

echo "== a write_json failure in the main flow"
write_json_fail_case() {
  # Pre-populate meta.json to ~65530 bytes and run under ulimit -f 64 so the
  # initial main-flow write_json fails inside its try/except block (EFBIG).
  # If write_json swallows its error, run.sh proceeds to start fuzzing.
  local out="$ST/writefail" rc tmp_left meta_ok=0
  case_start
  mkdir -p "$out"
  python3 - "$out/meta.json" <<'PY'
import json, sys
pad = "x" * (65530 - len('{\n  "zzpad": ""\n}'))
with open(sys.argv[1], "w", encoding="utf-8") as handle:
    json.dump({"zzpad": pad}, handle, indent=2, ensure_ascii=False)
PY
  ( ulimit -f 64; exec "$RUN" fuzz --repo "$REPO" --budget 5 --procs 1 --out "$out" ) > "$ST/writefail.out" 2>&1
  rc=$?
  invalid_if_env writefail "$ST/writefail.out" "$out" && return
  if python3 -c 'import json,sys; d=json.load(open(sys.argv[1],encoding="utf-8")); assert "zzpad" in d and "commit" not in d' "$out/meta.json" 2>/dev/null; then
    meta_ok=1
  fi
  tmp_left=$(find "$out" -maxdepth 1 -name '.meta.*.tmp' 2>/dev/null | wc -l)
  if [ "$rc" -ne 0 ] && [ ! -e "$out/fuzz.pid" ] && [ ! -e "$out/fuzz.log" ] \
      && [ "$tmp_left" -eq 0 ] && [ "$meta_ok" -eq 1 ]; then
    pass "writefail: main-flow write_json error aborted run.sh (rc $rc) before fuzzing, meta.json intact"
  else
    fail "writefail: rc=$rc, fuzz.pid=$([ -e "$out/fuzz.pid" ] && echo 1 || echo 0), tmp=$tmp_left, meta_ok=$meta_ok"
  fi
  if [ -z "$(work_dirs)" ]; then
    pass "writefail: no scratch tree left"
  else
    fail "writefail: scratch trees left: $(work_dirs)"
    rm -rf -- $(work_dirs)
  fi
  case_end "$ST/writefail.out"
}
write_json_fail_case

if [ "$FAILED" -ne 0 ]; then
  echo "SELFTEST FAILED"
  exit 1
fi
if [ "$INVALID" -ne 0 ]; then
  echo "SELFTEST INVALID: a case was refused or stopped by this machine (see INVALID above); nothing failed, rerun"
  exit 4
fi
echo "SELFTEST OK"
exit 0
