#!/usr/bin/env bash
# Occasional HypoFuzz run over the repository's existing Hypothesis property tests.
#
#   tools/hyp_fuzz/run.sh fuzz   [--budget 30m] [--procs 2] [--ref HEAD] [--repo DIR]
#                                [--out DIR] [--appenv-python PY] [-- PYTEST_SELECTORS...]
#   tools/hyp_fuzz/run.sh replay RUN_DIR [--repo DIR] [--appenv-python PY]
#   tools/hyp_fuzz/run.sh venv
#   tools/hyp_fuzz/run.sh selftest
#
# fuzz:   copies the tracked files of REF into a scratch tree, adds the scratch-only
#         fuzz profile (conftest_fuzz.py: example database, not derandomized), runs
#         `hypothesis fuzz` over every app/tests/test_*.py that imports hypothesis for
#         the budget, then replays (below). Nothing is written to the repository.
# replay: replays RUN_DIR's saved example database with pytest (no new examples),
#         records each shrunk failing example, calls the same example under app/env
#         (Python 3.10, the CI Hypothesis version) and writes report.md. A copy of
#         the database is used, so a stored failure can be replayed any number of times.
#
# HypoFuzz needs Hypothesis >= 6.171, which needs Python >= 3.11, so the fuzz venv is
# separate from app/env: Python 3.11 from app/requirements-hypfuzz.txt, built once
# under /var/tmp. Never install this into app/env (6.171+ changes the derandomized
# examples the CI profile draws, see #3413).
#
# Environment: AA2_HYPFUZZ_VENV_ROOT (default /var/tmp/aa2-hypfuzz-venv),
# AA2_HYPFUZZ_RESULTS (default /var/tmp/aa2-hypfuzz-results), AA2_APPENV_PYTHON,
# AA2_HYPFUZZ_MAX_PROCS (default 2; the most fuzz workers --procs may ask for),
# AA2_HYPFUZZ_MIN_AVAIL_GB (default 14; the run stops early below it),
# AA2_HYPFUZZ_MEMINFO (default /proc/meminfo; where available memory is read).
#
# Processes: `--procs N` starts N + 2 Python processes in the fuzz process group
# (the HypoFuzz parent, its multiprocessing Manager and N workers; measured 3 at
# --procs 1 and 4 at --procs 2), plus this script, which only sleeps. The default
# maximum of 2 keeps a run at 4 Python processes.
#
# Exit status: 0 complete (failures or not; read report.md), 2 usage or setup
# error (including an --out that already holds a database, too little available
# memory at the start, and a failed pack of the database, which keeps db/), 3 the
# run fuzzed or replayed nothing (report.md says why), 130 signal.
set -euo pipefail
unset ARGV0 GIT_DIR GIT_WORK_TREE GIT_EDITOR
# No GPU for anything this starts.
export HIP_VISIBLE_DEVICES='' ROCR_VISIBLE_DEVICES='' CUDA_VISIBLE_DEVICES=''

HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
TOOL_REPO=$(cd "$HERE/../.." && pwd)
REQUIREMENTS="$TOOL_REPO/app/requirements-hypfuzz.txt"
VENV_ROOT=${AA2_HYPFUZZ_VENV_ROOT:-/var/tmp/aa2-hypfuzz-venv}
RESULTS_ROOT=${AA2_HYPFUZZ_RESULTS:-/var/tmp/aa2-hypfuzz-results}
MAX_PROCS=${AA2_HYPFUZZ_MAX_PROCS:-2}
MIN_AVAIL_GB=${AA2_HYPFUZZ_MIN_AVAIL_GB:-14}
MEMINFO=${AA2_HYPFUZZ_MEMINFO:-/proc/meminfo}
# Experiment runtime data (about 1.1 GB): no unit test reads it.
EXCLUDE_PATHSPEC=':(exclude)ab_test_runtime'

WORK=''
CHILD_PID=''
RUN_DIR=''
REPORT_RC=0
INTERRUPTED=0

log() { printf '[hyp_fuzz %s] %s\n' "$(date '+%H:%M:%S')" "$*" >&2; }
die() { log "error: $*"; exit 2; }
usage() { sed -n '2,9p' "${BASH_SOURCE[0]}" | sed 's/^# \{0,1\}//' >&2; exit 2; }

group_alive() { ps -e -o pgid= | awk -v p="$1" '$1 == p { found = 1 } END { exit !found }'; }

stop_child() {
  # Stop the running child session (its own process group, from setsid) by PID.
  # SIGTERM to the whole group stops HypoFuzz at once (measured). SIGINT to its
  # parent did not stop it within 20 s in either kill test, so it is not used.
  local pid=$CHILD_PID started
  [ -n "$pid" ] || return 0
  started=$(date +%s.%N)
  kill -TERM -- "-$pid" 2>/dev/null || true
  for _ in $(seq 1 20); do group_alive "$pid" || break; sleep 0.5; done
  # Anything that ignored TERM for 10 s.
  kill -KILL -- "-$pid" 2>/dev/null || true
  wait "$pid" 2>/dev/null || true
  STOP_SECONDS=$(awk -v a="$started" -v b="$(date +%s.%N)" 'BEGIN { printf "%.1f", b - a }')
  log "stopped process group $pid in ${STOP_SECONDS}s"
  CHILD_PID=''
}

pack_db() {
  # A 30-minute database is ~200,000 small files: ~100 MB of data but ~800 MB on
  # btrfs (measured). Keep it packed; replay unpacks a copy into the scratch dir.
  # The archive is written under a temporary name and renamed into place, so
  # db.tar.gz exists only once it is complete; a half-written one never replaces it.
  # On a tar failure the partial archive is removed and db/ is kept.
  [ -d "$1/db" ] || return 0
  if ! tar -czf "$1/db.tar.gz.part" -C "$1" db; then
    rm -f -- "$1/db.tar.gz.part"
    return 1
  fi
  mv -f -- "$1/db.tar.gz.part" "$1/db.tar.gz" && rm -rf -- "$1/db"
}

cleanup() {
  local rc=$?
  # A second signal must not cut the cleanup short.
  trap '' INT TERM HUP
  stop_child
  if [ -n "$RUN_DIR" ] && [ -f "$RUN_DIR/db.tar.gz" ]; then
    # Stopped while the normal pack was deleting db/: the archive is complete
    # (run dirs start without one, and it appears only by rename), so the rest
    # of db/ is redundant. Repacking it would lose saved failures.
    rm -rf -- "$RUN_DIR/db"
  elif [ -n "$RUN_DIR" ] && [ -d "$RUN_DIR/db" ]; then
    # Stopped before the normal pack: keep the database, packed.
    local why="stopped by an error (exit $rc)"
    [ "$INTERRUPTED" -eq 1 ] && why="interrupted by a signal (exit $rc)"
    write_json "$RUN_DIR/meta.json" "fuzz_end=$(date '+%Y-%m-%d %H:%M:%S %Z')" \
      "fuzz_stop=$why" || true
    if ! pack_db "$RUN_DIR"; then
      log "could not pack $RUN_DIR/db; it is kept unpacked"
      write_json "$RUN_DIR/meta.json" "pack=failed; db/ kept unpacked" || true
    fi
  fi
  if [ -n "$WORK" ] && [ -d "$WORK" ]; then
    rm -rf -- "$WORK"
  fi
  exit "$rc"
}
on_signal() {
  # Ignore further signals from here on. cleanup ignores them too, and on a
  # normal exit or a die that is the only protection: keep both.
  trap '' INT TERM HUP
  # A signal that lands after cleanup has started but before its own ignore
  # runs here, inside cleanup: an exit now would end the shell with cleanup
  # half done (bash runs the EXIT trap once), so let cleanup finish instead.
  case " ${FUNCNAME[*]} " in *" cleanup "*) return ;; esac
  INTERRUPTED=1
  log "interrupted; cleaning up"
  exit 130
}
trap cleanup EXIT
trap on_signal INT TERM HUP

seconds_of() {
  case "$1" in
    *h) echo $(( ${1%h} * 3600 )) ;;
    *m) echo $(( ${1%m} * 60 )) ;;
    *s) echo $(( ${1%s} )) ;;
    *[!0-9]*|'') die "bad duration: $1" ;;
    *) echo "$1" ;;
  esac
}

run_group() {
  # run_group DIR LOG CMD... : run CMD in DIR as its own session, append to LOG, return its rc.
  local dir=$1 logfile=$2 rc=0; shift 2
  ( cd "$dir" && exec setsid "$@" ) >> "$logfile" 2>&1 &
  CHILD_PID=$!
  wait "$CHILD_PID" || rc=$?
  CHILD_PID=''
  return "$rc"
}

avail_gb() { awk '/^MemAvailable:/ { printf "%d", $2 / 1048576; exit }' "$MEMINFO"; }

ensure_venv() {
  [ -f "$REQUIREMENTS" ] || die "missing $REQUIREMENTS"
  local digest
  digest=$(sha256sum "$REQUIREMENTS" | cut -c1-12)
  VENV="$VENV_ROOT/$digest"
  if [ -f "$VENV/.aa2-hypfuzz-complete" ]; then
    return 0
  fi
  command -v uv >/dev/null || die "uv is required to build the Python 3.11 fuzz venv"
  log "building fuzz venv $VENV"
  rm -rf -- "$VENV"
  mkdir -p "$VENV_ROOT"
  nice -n 19 uv venv -q --python 3.11 "$VENV"
  VIRTUAL_ENV="$VENV" nice -n 19 uv pip install -q -r "$REQUIREMENTS"
  "$VENV/bin/hypothesis" --version >/dev/null
  printf '%s\n' "$digest" > "$VENV/.aa2-hypfuzz-complete"
}

resolve_appenv_python() {
  # $1: repo. Prefer the explicit choice, then that repo's env or its main checkout's,
  # then the same for the repository this tool lives in.
  local candidate common
  if [ -n "${APPENV_PY:-}" ]; then return 0; fi
  if [ -n "${AA2_APPENV_PYTHON:-}" ]; then APPENV_PY=$AA2_APPENV_PYTHON; return 0; fi
  for candidate in "$1" "$TOOL_REPO"; do
    if [ -x "$candidate/app/env/bin/python" ]; then APPENV_PY="$candidate/app/env/bin/python"; return 0; fi
    common=$(git -C "$candidate" rev-parse --path-format=absolute --git-common-dir 2>/dev/null || true)
    if [ -n "$common" ] && [ -x "$(dirname "$common")/app/env/bin/python" ]; then
      APPENV_PY="$(dirname "$common")/app/env/bin/python"
      return 0
    fi
  done
  APPENV_PY="$TOOL_REPO/app/env/bin/python"
}

make_work() {
  [ -n "$WORK" ] && return 0
  WORK=$(mktemp -d /var/tmp/aa2-hypfuzz-work.XXXXXX)
}

build_tree() {
  # $1 repo, $2 commit. Tracked files only, at that commit.
  local repo=$1 commit=$2
  make_work
  if [ -d "$WORK/tree" ]; then return 0; fi
  mkdir -p "$WORK/tree"
  git -C "$repo" archive "$commit" -- . "$EXCLUDE_PATHSPEC" | tar -x -C "$WORK/tree"
  [ -d "$WORK/tree/app/tests" ] || die "$commit has no app/tests"
  if [ -e "$WORK/tree/app/conftest.py" ]; then
    die "$commit already has app/conftest.py; refusing to replace it"
  fi
  cp -- "$HERE/conftest_fuzz.py" "$WORK/tree/app/conftest.py"
}

property_modules() {
  # Every test module that imports hypothesis, as pytest paths relative to app/.
  (cd "$WORK/tree/app" && grep -lE '^[[:space:]]*(import hypothesis|from hypothesis)' tests/test_*.py | sort) || true
}

write_json() {
  # write_json FILE key=value ... (values are strings; *_json keys are raw JSON).
  # Written to a temp file in the same directory and renamed into place so a
  # failed write (such as a full disk) never truncates an existing meta.json.
  # Preserves the existing file mode, or uses 0666 & ~umask for a new file.
  local file=$1; shift
  "$VENV/bin/python" - "$file" "$@" <<'PY'
import json, os, stat, sys, tempfile
path, *pairs = sys.argv[1:]
data = {}
try:
    mode = stat.S_IMODE(os.stat(path).st_mode)
    with open(path, encoding="utf-8") as handle:
        data = json.load(handle)
except FileNotFoundError:
    umask = os.umask(0o022)
    os.umask(umask)
    mode = 0o666 & ~umask
for pair in pairs:
    key, _, value = pair.partition("=")
    if key.endswith("_json"):
        data[key[:-5]] = json.loads(value)
    else:
        data[key] = value
directory = os.path.dirname(os.path.abspath(path))
fd, tmp = tempfile.mkstemp(prefix=".meta.", suffix=".tmp", dir=directory)
try:
    with os.fdopen(fd, "w", encoding="utf-8") as handle:
        os.fchmod(handle.fileno(), mode)
        json.dump(data, handle, indent=2, ensure_ascii=False)
        handle.flush()
    os.replace(tmp, path)
except BaseException:
    try:
        os.unlink(tmp)
    except OSError:
        pass
    raise
PY
}

meta_get() {
  # meta_get RUN_DIR KEY -> value (lists joined with newlines).
  "$VENV/bin/python" - "$1/meta.json" "$2" <<'PY'
import json, sys
value = json.load(open(sys.argv[1], encoding="utf-8"))[sys.argv[2]]
print("\n".join(value) if isinstance(value, list) else value)
PY
}

do_replay() {
  # $1 RUN_DIR. Needs VENV, WORK/tree at the run's commit, APPENV_PY.
  local run_dir=$1 stamp replay_dir rc entry name start
  local -a modules
  stamp=$(date -u '+%Y%m%dT%H%M%SZ')
  replay_dir="$run_dir/replay-$stamp"
  mkdir -p "$replay_dir/examples" "$replay_dir/appenv"
  mapfile -t modules < <(meta_get "$run_dir" modules)
  [ "${#modules[@]}" -gt 0 ] || die "no modules recorded in $run_dir/meta.json"
  rm -rf -- "$WORK/db-replay" "$WORK/db"
  if [ -f "$run_dir/db.tar.gz" ]; then
    tar -xzf "$run_dir/db.tar.gz" -C "$WORK" && mv -- "$WORK/db" "$WORK/db-replay"
  elif [ -d "$run_dir/db" ]; then
    cp -a -- "$run_dir/db" "$WORK/db-replay"
  else
    die "no example database in $run_dir"
  fi
  start=$(date '+%Y-%m-%d %H:%M:%S %Z')
  log "replaying the saved database (no new examples) -> $replay_dir"
  rc=0
  run_group "$WORK/tree/app" "$replay_dir/replay.log" env HYPOTHESIS_PROFILE=replay \
      AA2_HYPFUZZ_DB="$WORK/db-replay" AA2_HYPFUZZ_RECORD="$replay_dir/examples" \
      HYPOTHESIS_STORAGE_DIRECTORY="$WORK/hypothesis-home-replay" \
      nice -n 19 timeout 3600 "$VENV/bin/python" -m pytest -p no:cacheprovider -q -rfEs \
      "${modules[@]}" || rc=$?
  write_json "$replay_dir/replay.json" "start=$start" "end=$(date '+%Y-%m-%d %H:%M:%S %Z')" "rc=$rc"

  if [ -x "$APPENV_PY" ]; then
    write_json "$replay_dir/replay.json" \
      "appenv_python=$APPENV_PY ($("$APPENV_PY" -c 'import sys, hypothesis; print("Python", sys.version.split()[0], "Hypothesis", hypothesis.__version__)' 2>&1 | tail -n 1))"
    for entry in "$replay_dir"/examples/*.json; do
      [ -e "$entry" ] || continue
      name=$(basename "$entry")
      run_group "$WORK/tree/app" "$replay_dir/appenv.log" env PYTHONPATH=. HYPOTHESIS_PROFILE=ci \
          HYPOTHESIS_STORAGE_DIRECTORY="$WORK/hypothesis-home-appenv" \
          nice -n 19 timeout 600 "$APPENV_PY" "$HERE/appenv_check.py" "$entry" \
          "$replay_dir/appenv/$name" || true
    done
  else
    write_json "$replay_dir/replay.json" "appenv_python=not run: $APPENV_PY not found"
  fi
  REPORT_RC=0
  "$VENV/bin/python" "$HERE/report.py" "$run_dir" "$replay_dir" || REPORT_RC=$?
  REPORT="$replay_dir/report.md"
}

cmd_fuzz() {
  local budget=30m procs=2 ref=HEAD repo='' out='' commit stamp run_dir elapsed=0 stop_reason
  local -a selectors=()
  while [ $# -gt 0 ]; do
    case "$1" in
      --budget) budget=$2; shift 2 ;;
      --procs) procs=$2; shift 2 ;;
      --ref) ref=$2; shift 2 ;;
      --repo) repo=$2; shift 2 ;;
      --out) out=$2; shift 2 ;;
      --appenv-python) APPENV_PY=$2; shift 2 ;;
      --) shift; selectors=("$@"); break ;;
      *) usage ;;
    esac
  done
  local budget_s
  budget_s=$(seconds_of "$budget")
  case "$procs" in *[!0-9]*|'') die "bad --procs $procs" ;; esac
  [ "$procs" -ge 1 ] && [ "$procs" -le "$MAX_PROCS" ] || die "--procs must be 1..$MAX_PROCS"
  [ "$(avail_gb)" -ge "$MIN_AVAIL_GB" ] || die "only $(avail_gb) GB available; need $MIN_AVAIL_GB"
  repo=${repo:-$(git -C "$TOOL_REPO" rev-parse --show-toplevel)}
  repo=$(cd "$repo" && pwd)
  commit=$(git -C "$repo" rev-parse --verify "$ref^{commit}")
  if [ -n "$(git -C "$repo" status --porcelain --untracked-files=no 2>/dev/null)" ]; then
    log "note: uncommitted changes in $repo are not fuzzed; this run uses $commit"
  fi
  resolve_appenv_python "$repo"
  ensure_venv
  build_tree "$repo" "$commit"

  local -a modules
  if [ "${#selectors[@]}" -gt 0 ]; then
    modules=("${selectors[@]}")
  else
    mapfile -t modules < <(property_modules)
  fi
  [ "${#modules[@]}" -gt 0 ] || die "no test module imports hypothesis at $commit"

  stamp=$(date -u '+%Y%m%dT%H%M%SZ')
  run_dir=${out:-$RESULTS_ROOT/$stamp-${commit:0:9}}
  # cleanup trusts an existing db.tar.gz as this run's complete archive.
  if [ -e "$run_dir/db.tar.gz" ] || [ -e "$run_dir/db" ]; then
    die "$run_dir already holds an example database; choose a new --out"
  fi
  mkdir -p "$run_dir/db"
  run_dir=$(cd "$run_dir" && pwd)
  RUN_DIR=$run_dir
  local modules_json
  modules_json=$(printf '%s\n' "${modules[@]}" | "$VENV/bin/python" -c 'import json, sys; print(json.dumps(sys.stdin.read().split()))')
  local -a start_extra=()
  [ "$MEMINFO" != "/proc/meminfo" ] && start_extra+=("meminfo=$MEMINFO")
  write_json "$run_dir/meta.json" "repo=$repo" "ref=$ref" "commit=$commit" \
    "modules_json=$modules_json" "budget_s=$budget_s" "procs=$procs" \
    "python=$("$VENV/bin/python" -c 'import sys; print(sys.version.split()[0])')" \
    "hypothesis=$("$VENV/bin/python" -c 'import hypothesis; print(hypothesis.__version__)')" \
    "fuzz_start=$(date '+%Y-%m-%d %H:%M:%S %Z')" "${start_extra[@]}"

  log "fuzzing ${#modules[@]} module(s) at ${commit:0:9} for ${budget_s}s with $procs process(es) -> $run_dir"
  ( cd "$WORK/tree/app" && exec env HYPOTHESIS_PROFILE=fuzz AA2_HYPFUZZ_DB="$run_dir/db" \
      AA2_HYPFUZZ_RAN="$WORK/ran" \
      HYPOTHESIS_STORAGE_DIRECTORY="$WORK/hypothesis-home-fuzz" \
      setsid nice -n 19 "$VENV/bin/hypothesis" fuzz -n "$procs" --no-dashboard -- \
      -p no:cacheprovider "${modules[@]}" ) > "$run_dir/fuzz.log" 2>&1 &
  CHILD_PID=$!
  printf '%s\n' "$CHILD_PID" > "$run_dir/fuzz.pid"
  stop_reason="budget reached"
  local started=$SECONDS fuzz_rc='' detected='' avail stop_avail_kb=''
  STOP_SECONDS=''
  while kill -0 "$CHILD_PID" 2>/dev/null; do
    elapsed=$(( SECONDS - started ))
    if [ "$elapsed" -ge "$budget_s" ]; then break; fi
    avail=$(avail_gb)
    if [ "$avail" -lt "$MIN_AVAIL_GB" ]; then
      detected=$(date +%s.%N)
      stop_avail_kb=$(awk '/^MemAvailable:/ { printf "%d", $2; exit }' "$MEMINFO" 2>/dev/null || true)
      stop_reason="stopped early at ${elapsed}s: available memory fell below ${MIN_AVAIL_GB} GB (${avail} GB)"
      log "$stop_reason"
      break
    fi
    # Checked every second, so the memory stop acts within about a second
    # (the self-test fails any poll interval over 2 s).
    sleep 1
  done
  if ! kill -0 "$CHILD_PID" 2>/dev/null; then
    fuzz_rc=0
    wait "$CHILD_PID" || fuzz_rc=$?
    CHILD_PID=''
    if [ "$(( SECONDS - started ))" -lt "$budget_s" ]; then
      stop_reason="hypothesis fuzz exited by itself after $(( SECONDS - started ))s (rc $fuzz_rc); see fuzz.log"
      log "$stop_reason"
    fi
  else
    stop_child
  fi
  local tests_ran=0
  if [ -d "$WORK/ran" ]; then tests_ran=$(find "$WORK/ran" -type f | wc -l); fi
  local -a end_extra=()
  [ -n "$stop_avail_kb" ] && end_extra+=("fuzz_mem_avail_kb=$stop_avail_kb")
  write_json "$run_dir/meta.json" "fuzz_end=$(date '+%Y-%m-%d %H:%M:%S %Z')" \
    "fuzz_end_epoch=$(date +%s.%N)" "fuzz_detected_epoch=$detected" \
    "fuzz_stop=$stop_reason" "fuzz_stop_s=$STOP_SECONDS" "fuzz_rc=$fuzz_rc" \
    "fuzz_tests_ran=$tests_ran" \
    "fuzz_collected=$(grep -m1 -oE 'to fuzz [0-9]+ tests?( \(skipped [0-9]+ tests?\))?' "$run_dir/fuzz.log" || echo 'not reported; see fuzz.log')" \
    "${end_extra[@]}"
  if ! pack_db "$run_dir"; then
    # The run itself finished: keep its stop reason, record the pack failure,
    # and leave db/ for cleanup to keep as it is (no second attempt).
    write_json "$run_dir/meta.json" "pack=failed; db/ kept unpacked" || true
    RUN_DIR=''
    die "could not pack $run_dir/db (see the tar error above); the database is kept unpacked there"
  fi
  RUN_DIR=''

  do_replay "$run_dir"
  log "report: $REPORT"
  return "$REPORT_RC"
}

cmd_replay() {
  local run_dir='' repo='' commit
  while [ $# -gt 0 ]; do
    case "$1" in
      --repo) repo=$2; shift 2 ;;
      --appenv-python) APPENV_PY=$2; shift 2 ;;
      -*) usage ;;
      *) run_dir=$1; shift ;;
    esac
  done
  [ -n "$run_dir" ] && [ -f "$run_dir/meta.json" ] || die "replay needs a run directory with meta.json"
  run_dir=$(cd "$run_dir" && pwd)
  ensure_venv
  repo=${repo:-$(meta_get "$run_dir" repo)}
  commit=$(meta_get "$run_dir" commit)
  git -C "$repo" cat-file -e "$commit^{commit}" || die "$repo does not have $commit"
  resolve_appenv_python "$repo"
  build_tree "$repo" "$commit"
  do_replay "$run_dir"
  log "report: $REPORT"
  return "$REPORT_RC"
}

case "${1:-}" in
  fuzz) shift; cmd_fuzz "$@" ;;
  replay) shift; cmd_replay "$@" ;;
  venv) ensure_venv; echo "$VENV" ;;
  selftest) shift; exec bash "$HERE/selftest.sh" "$@" ;;
  *) usage ;;
esac
