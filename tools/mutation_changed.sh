#!/usr/bin/env bash
# Changed-lines mutation testing (fermut + Cosmic Ray) for app/ and tools/ modules.
#
#   tools/mutation_changed.sh <base-ref> <module>... <test module>...
#   tools/mutation_changed.sh origin/main app/cast_list.py test_cast_list test_incremental_cast
#   tools/mutation_changed.sh 364600a77 app/routers/script.py tests.test_script_router
#   tools/mutation_changed.sh origin/main tools/triage_label_audit.py tests.test_triage_label_audit
#   tools/mutation_changed.sh --setup        # create the tool venv once
#
# Mutates ONLY the lines the named modules changed since the merge base of
# <base-ref> and HEAD, with two tools whose operator sets complement each
# other (REPORT_cosmicray_trial1 / REPORT_mutation_tools_trial1):
#   * fermut 0.9.3 (--diff-only, pytest runner, per-test coverage selection);
#   * Cosmic Ray 8.9.0 (cr-filter-git, unittest runner, fixed timeout).
# One report lists each tool's executed / killed / survived counts with every
# survivor's diff, then a merged survivor list by line so overlaps are visible.
# Whole-module mutmut stays tools/mutation_check.sh.
#
# WHY A SCRATCH COPY. Both tools write mutants into source files. As in
# tools/mutation_check.sh, only TRACKED files are copied into a scratch tree
# outside the checkout, so untracked data (.env, config.json, voices) never
# reaches it and the checkout is only read. The scratch gets its own two-commit
# Git history: commit 1 holds every file as in the working tree EXCEPT the named
# modules, which hold their merge-base version; commit 2 is the working tree.
# Both tools' diff filters therefore see exactly the named modules' changes,
# including uncommitted edits, and nothing else.
#
# Module arguments are paths under app/ (app/x.py, app/routers/x.py, x.py,
# routers/x.py) or .py files under tools/ (tools/x.py, tools/sub/x.py). An
# argument whose file name starts with test_ is a test module
# (test_x, test_x.py, app/tests/test_x.py, tests.test_x).
#
# Interpreters:
#   AA2_MUTATION_TOOLS_PYTHON  interpreter with fermut, cosmic-ray, pytest and
#                              pytest-cov (default /var/tmp/aa2-mutation-venv/
#                              bin/python). Never app/env. It must also see the
#                              test environment's packages: `--setup` writes a
#                              .pth file that appends them after its own.
#   AA2_MUTATION_TEST_PYTHON   interpreter for the unittest runs (default
#                              app/env/bin/python of this checkout, else of the
#                              main checkout that owns this worktree)
# Other environment:
#   AA2_MUTATION_TOOLS         both (default), fermut or cosmic-ray. A skipped
#                              tool is a WARNING in the report (exit 3).
#   AA2_MUTATION_TMP           parent for the scratch tree (default /var/tmp,
#                              whatever $TMPDIR says); must be outside the
#                              checkout. Not RAM /tmp: fermut copies the tree
#                              once per worker, and a copy is about 1 GB.
#   AA2_MUTATION_REPORT_DIR    where report.txt and the raw tool output go
#                              (default $AA2_MUTATION_TMP/aa2-mutation-changed-
#                              reports/<first module>); outside the checkout
#   AA2_MUTATION_JOBS          fermut workers, 1-4 (default 3)
#   AA2_MUTATION_CR_WORKERS    Cosmic Ray workers (default 0 = one serial
#                              local run). N >= 1 starts N http workers, each in
#                              its own scratch copy, bound to 127.0.0.1 only.
#                              This box: keep N within the process limit.
#                              A many-core box (Thunder) can take 14.
#                              Parallel load makes some tests fail now and
#                              then. So after the parallel pass the workers
#                              stop and every kill runs again ON ITS OWN (local
#                              distributor, nothing else of this run running),
#                              with a timeout from a baseline measured at that
#                              moment. Only a mutant killed again counts as
#                              killed; the report lists every one that flipped,
#                              with the test that failed it on the first pass.
#   AA2_MUTATION_CR_MAX_SECS   wall-clock cap on Cosmic Ray exec, recheck
#                              included (default 3600, 0 = none). At the cap
#                              the run stops, and the report gives executed of
#                              planned and a WARNING. Before exec the wrapper
#                              prints an estimate: mutants x unittest baseline
#                              / workers, plus the recheck's worst case. The
#                              baseline is measured once, under whatever load
#                              the box has then: on a shared box (Thunder),
#                              check `uptime` before trusting the estimate.
#   AA2_MUTATION_KEEP=1        keep the scratch tree for debugging
#
# Setup traps this script handles (each one failed in the 2026-12-17 trials):
#   * fermut --diff-only fails when PATH is a single file: PATH is app, tools, or .
#   * Per-test coverage must be built by pytest from the repository root, or
#     every mutant is a pytest usage error.
#   * fermut's schemata mode collects all of app/tests and fails: --no-schemata.
#   * fermut's unittest runner gives false kills: --runner pytest.
#   * fermut's baseline runs the whole tests directory, which is not green in a
#     tracked-only copy: the wrapper runs the named tests itself (they must
#     pass) and hands fermut the measured time (--no-verify-baseline
#     --baseline-secs).
#   * Cosmic Ray edits files in place: it runs only in the scratch, after
#     fermut, and the wrapper checks the named modules are back to the head
#     version after each tool.
#   * Cosmic Ray needs a fixed timeout: max(30 s, 6 x the measured unittest
#     baseline). Load can still push a survivor past it, so a serial run reruns
#     its timeout kills on their own with a timeout from a fresh baseline.
#   * Cosmic Ray keeps only the test command's stdout: the test command is a
#     script that runs unittest with 2>&1, so a kill names its failing test.
#   * Cosmic Ray's survival rate counts executed mutants only (the git filter
#     marks the rest SKIPPED).
#   PYTHONDONTWRITEBYTECODE=1 and PYTHONHASHSEED=0 are exported; every tool run
#   is at nice 19. ALEXANDRIA_DATA_DIR and the other runtime-path variables are
#   unset, so each copy keeps its task locks under its own root.
#
# Signals: INT, TERM and HUP stop the running tool's process group and remove
# the scratch tree. SIGKILL cannot run traps; the wrapper prints each tool's
# group id so it can be stopped with `kill -- -<pgid>`.
#
# Cosmic Ray cannot select tests per mutant: every mutant runs the whole test
# command. Name only the test modules that exercise the change.
#
# Failures keep their evidence: once the scratch exists, a failing step copies
# every log and any finished results to the report directory before exiting,
# and the message names the kept file. A tool that fails does not stop the
# other one; the report is still written.
#
# Exit: 0 the run completed (survivors are findings, not failures), 1 fatal or
# a tool failed (the report, if written, says which), 2 usage, 3 completed
# with a WARNING (a tool skipped or capped, an unchanged module, errors or
# pending mutants): the counts are incomplete.
# POSIX + bash only. NOT part of the required CI path.
set -euo pipefail

# Clear inherited Git state before the first git call (see mutation_check.sh:
# a hook's GIT_DIR once made `git -C scratch add` stage into the live index).
for _git_env in ${!GIT_@}; do
    unset "$_git_env"
done
unset _git_env
unset ARGV0 PYTHONHOME PYTHONSTARTUP LD_LIBRARY_PATH APPDIR APPIMAGE

ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
HERE=$ROOT/tools
DEFAULT_VENV=/var/tmp/aa2-mutation-venv
FERMUT_VERSION=0.9.3
COSMIC_RAY_VERSION=8.9.0

die() { echo "mutation_changed: $*" >&2; exit 2; }
fatal() { echo "mutation_changed: $*" >&2; exit 1; }
say() { echo "mutation_changed: $*" >&2; }

# shellcheck source=tools/mutation_copy_common.sh
source "$HERE/mutation_copy_common.sh"

usage() {
    sed -n '2,8p' "${BASH_SOURCE[0]}" | sed 's/^# \{0,1\}//' >&2
    echo "See the header of tools/mutation_changed.sh for the environment variables." >&2
    exit 2
}

# Make an interpreter path absolute without resolving a venv symlink.
absolute_python() {
    local p=$1
    if [ "${p#*/}" = "$p" ]; then
        command -v "$p" || true
    elif [ "${p#/}" = "$p" ]; then
        echo "$(cd "$(dirname "$p")" && pwd)/$(basename "$p")"
    else
        echo "$p"
    fi
}

default_test_python() {
    if [ -x "$ROOT/app/env/bin/python" ]; then
        echo "$ROOT/app/env/bin/python"
        return
    fi
    # A linked worktree has no app/env; use the main checkout's.
    local common
    common=$(git -C "$ROOT" rev-parse --path-format=absolute --git-common-dir 2>/dev/null || true)
    if [ -n "$common" ] && [ -x "$(dirname "$common")/app/env/bin/python" ]; then
        echo "$(dirname "$common")/app/env/bin/python"
    fi
}

TEST_PY=$(absolute_python "${AA2_MUTATION_TEST_PYTHON:-$(default_test_python)}")

if [ "${1:-}" = "--setup" ]; then
    venv=${AA2_MUTATION_TOOLS_VENV:-$DEFAULT_VENV}
    [ -n "$TEST_PY" ] && [ -x "$TEST_PY" ] || die "no test interpreter; set AA2_MUTATION_TEST_PYTHON"
    case "$(cd "$(dirname "$venv")" 2>/dev/null && pwd -P)/" in
        "$(cd "$ROOT" && pwd -P)"/*) die "the tool venv must be outside the checkout" ;;
    esac
    base_py=$("$TEST_PY" -c 'import sys; print(sys.executable)')
    if [ ! -x "$venv/bin/python" ]; then
        if command -v uv >/dev/null 2>&1; then
            uv venv -q --python "$base_py" "$venv"
        else
            "$base_py" -m venv "$venv"
        fi
    fi
    if command -v uv >/dev/null 2>&1; then
        uv pip install -q --python "$venv/bin/python" -r "$ROOT/app/requirements-mutation-changed.txt"
    else
        "$venv/bin/python" -m pip install -q -r "$ROOT/app/requirements-mutation-changed.txt"
    fi
    # Append the test environment's packages AFTER the venv's own, so the
    # pinned pytest/coverage win and the app's imports resolve.
    test_site=$("$TEST_PY" -c 'import site; print("\n".join(site.getsitepackages()))')
    venv_site=$("$venv/bin/python" -c 'import site; print(site.getsitepackages()[0])')
    printf '%s\n' "$test_site" > "$venv_site/aa2_test_env.pth"
    say "tool venv ready: $venv/bin/python (test packages from $TEST_PY)"
    exit 0
fi

[ $# -ge 3 ] || usage
BASE_REF=$1
shift

# --- Arguments: modules and test modules. ---
modules=()
module_repo_paths=()
test_modules=()
has_app=0
has_tools=0
for a in "$@"; do
    b=${a##*/}
    b=${b%.py}
    b=${b#tests.}
    case "$b" in
        test_*)
            [ -f "$ROOT/app/tests/$b.py" ] || die "no such test module: app/tests/$b.py"
            test_modules+=("tests.$b")
            ;;
        *)
            m=${a#./}
            case "$m" in
                /*|*..*|*\\*|*//*) die "module must be a tracked Python file under app/ or tools/, got '$a'" ;;
            esac
            case "/$m/" in
                */./*) die "module must be a tracked Python file under app/ or tools/, got '$a'" ;;
            esac
            if [[ "$m" == tools/* ]]; then
                case "$m" in
                    *.py) ;;
                    *) die "module under tools/ must be a .py file, got '$a'" ;;
                esac
                [ ! -L "$ROOT/$m" ] || die "module must be a regular file, not a symlink: $m"
                ! path_has_symlink_component "$ROOT" "$m" || \
                    die "module path must not traverse a symlink: $m"
                [ -f "$ROOT/$m" ] || die "no such module: $m"
                git -C "$ROOT" ls-files --error-unmatch -- "$m" >/dev/null 2>&1 || \
                    die "$m is not tracked; only tracked files are copied"
                is_tracked_regular_file "$ROOT" "$m" || \
                    die "module must be a tracked regular file, not a symlink: $m"
                modules+=("$m")
                module_repo_paths+=("$m")
                has_tools=1
            else
                case "$m" in
                    app/*) m=${m#app/} ;;
                esac
                case "$m" in
                    *.py) ;;
                    *) m=$m.py ;;
                esac
                case "$m" in
                    tests/*|tools/*) die "module must be a production file under app/ or tools/, got '$a'" ;;
                esac
                [ ! -L "$ROOT/app/$m" ] || die "module must be a regular file, not a symlink: app/$m"
                ! path_has_symlink_component "$ROOT" "app/$m" || \
                    die "module path must not traverse a symlink: app/$m"
                [ -f "$ROOT/app/$m" ] || die "no such module: app/$m"
                git -C "$ROOT" ls-files --error-unmatch -- "app/$m" >/dev/null 2>&1 || \
                    die "app/$m is not tracked; only tracked files are copied"
                is_tracked_regular_file "$ROOT" "app/$m" || \
                    die "module must be a tracked regular file, not a symlink: app/$m"
                modules+=("$m")
                module_repo_paths+=("app/$m")
                has_app=1
            fi
            ;;
    esac
done
[ ${#modules[@]} -ge 1 ] || die "name at least one app/ or tools/ module"
[ ${#test_modules[@]} -ge 1 ] || die "name at least one test module"

# --- Which tools, and Cosmic Ray's limits. ---
tools_sel=${AA2_MUTATION_TOOLS:-both}
case "$tools_sel" in
    both) run_fermut=1; run_cr=1 ;;
    fermut) run_fermut=1; run_cr=0 ;;
    cosmic-ray) run_fermut=0; run_cr=1 ;;
    *) die "AA2_MUTATION_TOOLS must be both, fermut or cosmic-ray, got '$tools_sel'" ;;
esac
cr_workers=${AA2_MUTATION_CR_WORKERS:-0}
[[ $cr_workers =~ ^[0-9]+$ ]] && [ "$cr_workers" -le 64 ] || \
    die "AA2_MUTATION_CR_WORKERS must be 0-64, got '$cr_workers'"
cr_cap=${AA2_MUTATION_CR_MAX_SECS:-3600}
[[ $cr_cap =~ ^[0-9]+$ ]] || die "AA2_MUTATION_CR_MAX_SECS must be whole seconds, got '$cr_cap'"

# --- Interpreters. ---
TOOLS_PY=$(absolute_python "${AA2_MUTATION_TOOLS_PYTHON:-$DEFAULT_VENV/bin/python}")
[ -n "$TOOLS_PY" ] && [ -x "$TOOLS_PY" ] || \
    die "no tool interpreter at '${AA2_MUTATION_TOOLS_PYTHON:-$DEFAULT_VENV/bin/python}'; run tools/mutation_changed.sh --setup"
[ -n "$TEST_PY" ] && [ -x "$TEST_PY" ] || die "no test interpreter; set AA2_MUTATION_TEST_PYTHON"
TOOLS_BIN=$(dirname "$TOOLS_PY")
fermut_v="not run"
cr_v="not run"
if [ "$run_fermut" = 1 ]; then
    [ -x "$TOOLS_BIN/fermut" ] || die "fermut is missing beside $TOOLS_PY; run tools/mutation_changed.sh --setup"
    "$TOOLS_PY" -c 'import pytest, pytest_cov, coverage' >/dev/null 2>&1 || \
        die "pytest, pytest-cov or coverage is missing in $TOOLS_PY; run tools/mutation_changed.sh --setup"
    fermut_v=$("$TOOLS_BIN/fermut" --version 2>/dev/null | awk '{print $NF}')
    [ "$fermut_v" = "$FERMUT_VERSION" ] || die "fermut $fermut_v found, $FERMUT_VERSION pinned; run --setup"
fi
if [ "$run_cr" = 1 ]; then
    for exe in cosmic-ray cr-filter-git; do
        [ -x "$TOOLS_BIN/$exe" ] || die "$exe is missing beside $TOOLS_PY; run tools/mutation_changed.sh --setup"
    done
    cr_v=$("$TOOLS_PY" -c 'from importlib.metadata import version; print(version("cosmic-ray"))' 2>/dev/null || echo unknown)
    [ "$cr_v" = "$COSMIC_RAY_VERSION" ] || die "cosmic-ray $cr_v found, $COSMIC_RAY_VERSION pinned; run --setup"
fi

jobs=${AA2_MUTATION_JOBS:-3}
case "$jobs" in
    1|2|3|4) ;;
    *) die "AA2_MUTATION_JOBS must be 1-4, got '$jobs'" ;;
esac

# --- Base: the merge base of <base-ref> and HEAD, like a PR diff. ---
git -C "$ROOT" rev-parse --is-inside-work-tree >/dev/null 2>&1 || \
    die "$ROOT is not a Git work tree"
base_sha=$(git -C "$ROOT" rev-parse --verify -q "$BASE_REF^{commit}") || die "unknown base ref: $BASE_REF"
head_sha=$(git -C "$ROOT" rev-parse HEAD)
merge_base=$(git -C "$ROOT" merge-base "$base_sha" "$head_sha") || die "no merge base of $BASE_REF and HEAD"

# --- Output locations, both outside the checkout. ---
ROOT_REAL=$(cd "$ROOT" && pwd -P)
canonical_path() { "$TOOLS_PY" -c 'import os, sys; print(os.path.realpath(sys.argv[1]))' "$1"; }
inside_checkout() {
    case "$1/" in
        "$ROOT_REAL"/*) return 0 ;;
    esac
    return 1
}
# Not $TMPDIR: on this machine it is often RAM /tmp, and the scratch is ~1 GB.
tmp_parent=${AA2_MUTATION_TMP:-/var/tmp}
tmp_parent_real=$(canonical_path "$tmp_parent") || die "cannot resolve AA2_MUTATION_TMP '$tmp_parent'"
inside_checkout "$tmp_parent_real" && die "AA2_MUTATION_TMP must be outside the checkout ($ROOT); got $tmp_parent"
first=${modules[0]%.py}
report_dir=${AA2_MUTATION_REPORT_DIR:-$tmp_parent/aa2-mutation-changed-reports/${first//\//_}}
report_dir_real=$(canonical_path "$report_dir") || die "cannot resolve AA2_MUTATION_REPORT_DIR '$report_dir'"
inside_checkout "$report_dir_real" && die "AA2_MUTATION_REPORT_DIR must be outside the checkout ($ROOT); got $report_dir"

# --- Scratch tree and cleanup. Nothing below writes to $ROOT. ---
mkdir -p "$tmp_parent"
WORK=$(mktemp -d "$tmp_parent/aa2-mutation-changed.XXXXXX") || fatal "cannot create scratch dir"
say "scratch: $WORK"
child=
groups=()

# kill_group <pgid>: TERM the whole group, give it 2 s, then KILL what is left.
kill_group() {
    local g=$1
    kill -TERM -- "-$g" 2>/dev/null || kill -TERM "$g" 2>/dev/null || true
    for _ in 1 2 3 4 5 6 7 8 9 10; do
        kill -0 -- "-$g" 2>/dev/null || break
        sleep 0.2
    done
    kill -KILL -- "-$g" 2>/dev/null || true
}
stop_workers() {
    local g
    for g in "${groups[@]}"; do
        kill_group "$g"
    done
    groups=()
}
cleanup() {
    [ "${cleaned:-0}" = 1 ] && return 0
    cleaned=1
    if [ -n "${child:-}" ]; then
        kill_group "$child"
        wait "$child" 2>/dev/null || true
        child=
    fi
    stop_workers
    if [ "${AA2_MUTATION_KEEP:-0}" = 1 ]; then
        say "scratch kept at $WORK"
    else
        rm -rf "$WORK"
    fi
}
trap cleanup EXIT
stop_child() {
    cleanup
    exit $((128 + $1))
}
trap 'stop_child 2' INT
trap 'stop_child 15' TERM
trap 'stop_child 1' HUP

# start_group <log> <dir> <cmd...>: start a command at nice 19 in its own
# process group (so a signal can stop all of it); sets $child.
start_group() {
    local log=$1 dir=$2
    shift 2
    set -m
    ( cd "$dir" && exec nice -n 19 "$@" ) > "$log" 2>&1 &
    child=$!
    set +m
    say "process group $child ($(basename "$log")); after a SIGKILL of this wrapper: kill -- -$child"
}

# run_group <log> <dir> <cmd...>: start_group and wait; returns its exit code.
run_group() {
    start_group "$@"
    local rc=0
    wait "$child" || rc=$?
    child=
    return $rc
}

# run_group_capped <secs> <log> <dir> <cmd...>: run_group, but stop the group
# after <secs> (0 = no cap) and set capped=1.
run_group_capped() {
    local cap=$1
    shift
    capped=0
    start_group "$@"
    if [ "$cap" -gt 0 ]; then
        local deadline=$((SECONDS + cap))
        while kill -0 "$child" 2>/dev/null; do
            if [ "$SECONDS" -ge "$deadline" ]; then
                capped=1
                kill_group "$child"
                break
            fi
            sleep 1
        done
    fi
    local rc=0
    wait "$child" || rc=$?
    child=
    return $rc
}

# keep_evidence: copy every log and finished result to the report directory.
keep_evidence() {
    mkdir -p "$report_dir"
    rm -f "$report_dir"/report.txt "$report_dir"/survivors.json "$report_dir"/*.log "$report_dir"/lane.diff \
        "$report_dir"/fermut.json "$report_dir"/cosmic-ray.sqlite "$report_dir"/cosmic-ray.toml \
        "$report_dir"/cosmic-ray-recheck.toml "$report_dir"/cosmic_ray_first_kills.json "$report_dir"/run_tests.sh
    cp -a "$OUT/." "$report_dir/"
}

# fail_keep <log name> <message>: print the log's tail, keep the evidence, exit 1.
fail_keep() {
    tail -n 30 "$OUT/$1" >&2 2>/dev/null || true
    keep_evidence
    fatal "$2; log kept at $report_dir/$1"
}

REPO=$WORK/repo
OUT=$WORK/report
mkdir -p "$REPO/app" "$OUT" "$WORK/tmp"
export TMPDIR=$WORK/tmp

# Copy tracked files only (shared with tools/mutation_check.sh).
copy_tracked_repo_files "$ROOT" "$REPO" "$WORK/tracked-files" "$TOOLS_PY" fatal
find "$REPO" -name __pycache__ -type d -prune -exec rm -rf {} + 2>/dev/null || true
find "$REPO" \( -name '*.pyc' -o -name '.coverage' -o -name '.pytest_cache' \) -delete 2>/dev/null || true
# Small tracked data files the selected tests name literally.
copy_named_ab_test_runtime_files "$ROOT" "$REPO" "${test_modules[@]}"
copy_named_github_files "$ROOT" "$REPO" "${test_modules[@]}"

# Two-commit history: base versions of the named modules, then the head.
for rel in "${module_repo_paths[@]}"; do
    ! path_has_symlink_component "$REPO" "$rel" || \
        fatal "$rel is a symlink or traverses a symlink in the scratch copy"
    [ -f "$REPO/$rel" ] || fatal "$rel is not available in the scratch copy"
done
mkdir -p "$WORK/head"
for rel in "${module_repo_paths[@]}"; do
    mkdir -p "$WORK/head/$(dirname "$rel")"
    cp -p "$REPO/$rel" "$WORK/head/$rel"
    if git -C "$ROOT" cat-file -e "$merge_base:$rel" 2>/dev/null; then
        ! path_has_symlink_component "$REPO" "$rel" || \
            fatal "$rel is a symlink or traverses a symlink in the scratch copy"
        rm -f "$REPO/$rel"
        git -C "$ROOT" show "$merge_base:$rel" > "$REPO/$rel"
    else
        rm -f "$REPO/$rel"   # new module: every line is a changed line
    fi
done
sgit() {
    git -C "$REPO" -c core.hooksPath=/dev/null -c commit.gpgsign=false \
        -c user.name=mutation-changed -c user.email=mutation-changed@localhost "$@"
}
sgit init -q
sgit add -A -f
sgit commit -q --allow-empty -m "base: named modules at $merge_base"
sgit tag mutation-base
for rel in "${module_repo_paths[@]}"; do
    cp -p "$WORK/head/$rel" "$REPO/$rel"
done
sgit add -A -f
sgit commit -q --allow-empty -m "head: working tree of $head_sha"
changed_lines=$(sgit diff -U0 mutation-base HEAD -- "${module_repo_paths[@]}" | grep -c '^+[^+]' || true)
[ "$changed_lines" -gt 0 ] || fatal "the named modules have no added or changed lines since $merge_base"
sgit diff -U0 mutation-base HEAD -- "${module_repo_paths[@]}" > "$OUT/lane.diff"
notes=()
for rel in "${module_repo_paths[@]}"; do
    n=$(sgit diff -U0 mutation-base HEAD -- "$rel" | grep -c '^+[^+]' || true)
    if [ "$n" = 0 ]; then
        notes+=("$rel has no added or changed lines since $merge_base; nothing in it was mutated")
        say "WARNING: $rel has no added or changed lines; nothing in it is mutated"
    fi
done

modules_unchanged() {
    local rel
    for rel in "${module_repo_paths[@]}"; do
        cmp -s "$WORK/head/$rel" "$REPO/$rel" || return 1
    done
    return 0
}
restore_modules() {
    local rel
    for rel in "${module_repo_paths[@]}"; do
        cp -p "$WORK/head/$rel" "$REPO/$rel"
    done
}

if [ "$has_tools" = 1 ] && [ "$has_app" = 1 ]; then
    fermut_root=.
    cov_args=(--cov="$REPO/app" --cov="$REPO/tools")
    cr_cwd=$REPO
    cr_mod_paths=("${module_repo_paths[@]}")
    cr_test_chdir='os.chdir("app")'
elif [ "$has_tools" = 1 ]; then
    fermut_root=tools
    cov_args=(--cov="$REPO/tools" --cov="$REPO/app")
    cr_cwd=$REPO
    cr_mod_paths=("${module_repo_paths[@]}")
    cr_test_chdir='os.chdir("app")'
else
    fermut_root=app
    cov_args=(--cov="$REPO/app")
    cr_cwd=$REPO/app
    cr_mod_paths=("${modules[@]}")
    cr_test_chdir=
fi

export PYTHONPATH="$REPO/app:$REPO"
# An inherited data dir (aa2py and GUIDE's Thunder recipe set one) would put
# every worker's task locks in ONE folder, so a test in one worker blocks the
# same test in another, and the tests would write into the caller's real data.
# Unset, each copy (scratch or worker) keeps its runtime state under its own
# root, which the worker copies start without (see the untracked-file drop).
unset ALEXANDRIA_DATA_DIR ALEXANDRIA_RUNTIME_ROOT ALEXANDRIA_MANUAL_LLM_DATA_DIR ALEXANDRIA_REVIEW_CANCEL_FILE
export ALEXANDRIA_GPU_LOCK_HELD=0 CUDA_VISIBLE_DEVICES=-1 HIP_VISIBLE_DEVICES=-1 ROCR_VISIBLE_DEVICES=-1
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTHONHASHSEED=0 PYTHONDONTWRITEBYTECODE=1

test_files=()
for t in "${test_modules[@]}"; do
    test_files+=("app/tests/${t#tests.}.py")
done

say "base $BASE_REF -> merge base $merge_base; $changed_lines changed lines in ${modules[*]}"
say "scratch copy at $REPO (checkout is not modified)"
start_all=$(date +%s)
elapsed() { "$TOOLS_PY" -c "import sys; print(round(float(sys.argv[2]) - float(sys.argv[1]), 1))" "$1" "$(date +%s.%N)"; }

# --- Baselines. They must pass, or every mutant would look killed. ---
t0=$(date +%s.%N)
run_group "$OUT/baseline_unittest.log" "$REPO/app" "$TEST_PY" -m unittest "${test_modules[@]}" || \
    fail_keep baseline_unittest.log "unittest baseline failed"
unittest_secs=$(elapsed "$t0")

pytest_secs=n/a
fermut_secs=0
fermut_status="skipped: AA2_MUTATION_TOOLS=$tools_sel"
if [ "$run_fermut" = 1 ]; then
    hyp_args=()
    if "$TOOLS_PY" -c 'import hypothesis' >/dev/null 2>&1; then
        hyp_args=(--hypothesis-seed 0)
    fi
    t0=$(date +%s.%N)
    run_group "$OUT/coverage_build.log" "$REPO" \
        env COVERAGE_CORE=ctrace COVERAGE_FILE="$REPO/.coverage" "$TOOLS_PY" -m pytest -q -p no:cacheprovider "${cov_args[@]}" --cov-context=test --cov-report= \
        "${test_files[@]}" || \
        fail_keep coverage_build.log "pytest baseline (coverage build) failed"
    pytest_secs=$(elapsed "$t0")
    [ -s "$REPO/.coverage" ] || fail_keep coverage_build.log "coverage build wrote no .coverage"

    # --- fermut. A failure is recorded, and Cosmic Ray still runs. ---
    t0=$(date +%s)
    fermut_rc=0
    run_group "$OUT/fermut.log" "$REPO" "$TOOLS_BIN/fermut" run "$fermut_root" \
        --tests app/tests --python "$TOOLS_PY" --runner pytest --no-schemata \
        --diff-only mutation-base --coverage "$REPO/.coverage" \
        --no-verify-baseline --baseline-secs "$pytest_secs" \
        --jobs "$jobs" --no-cache --no-history --no-fail \
        "${hyp_args[@]}" --json "$WORK/fermut.json" || fermut_rc=$?
    fermut_secs=$(( $(date +%s) - t0 ))
    fermut_status=ran
    if [ "$fermut_rc" != 0 ]; then
        tail -n 40 "$OUT/fermut.log" >&2
        fermut_status="failed: exit $fermut_rc; see fermut.log"
        say "fermut failed (exit $fermut_rc); its log is kept in the report directory"
    fi
    modules_unchanged || fail_keep fermut.log "fermut left a named module changed in the scratch"
fi

# --- Cosmic Ray. Its timeout is fixed, so derive it from the baseline. ---
cr_secs=0
cr_rechecked=n/a
cr_timeout=n/a
cr_estimate=n/a
cr_recheck_baseline=n/a
cr_recheck_timeout=n/a
cr_recheck_secs=n/a
cr_status="skipped: AA2_MUTATION_TOOLS=$tools_sel"
CRDB=$OUT/cosmic-ray.sqlite
FIRST_KILLS=$OUT/cosmic_ray_first_kills.json
# The rows a recheck reruns: every kill of a parallel pass (load from the
# other workers can fail a test), every timeout of a serial one (load from
# outside can push a survivor past the timeout).
if [ "$cr_workers" -gt 0 ]; then
    recheck_scope=parallel
    recheck_where="upper(test_outcome) = 'KILLED'"
else
    recheck_scope=timeouts
    recheck_where="upper(test_outcome) = 'KILLED' and trim(output) = 'timeout'"
fi

# cr_count: how many result rows match $recheck_where.
cr_count() {
    "$TOOLS_PY" - "$CRDB" "$recheck_where" <<'PY'
import sqlite3, sys
db = sqlite3.connect(sys.argv[1])
print(db.execute("select count(*) from work_results where " + sys.argv[2]).fetchone()[0])
PY
}

# cr_left: seconds left under the cap (0 = no cap; -1 = spent).
cr_left() {
    if [ "$cr_cap" = 0 ]; then
        echo 0
    else
        local left=$(( cr_cap - ($(date +%s) - t0) ))
        [ "$left" -gt 0 ] || left=-1
        echo "$left"
    fi
}

# write_cr_toml <file> <timeout> <distributor block>
# cr_timeout_for <baseline secs>: the Cosmic Ray timeout for a baseline,
# max(30 s, 6 x baseline). The first pass and the recheck both use it.
cr_timeout_for() {
    "$TOOLS_PY" -c "import sys; print(max(30.0, round(6 * float(sys.argv[1]), 1)))" "$1"
}

write_cr_toml() {
    cat > "$1" <<TOML
[cosmic-ray]
module-path = [${mod_list%, }]
timeout = $2
excluded-modules = []
test-command = '$OUT/run_tests.sh'

[cosmic-ray.distributor]
$3

[cosmic-ray.filters.git-filter]
branch = 'mutation-base'
TOML
}

# cr_recheck: rerun the first pass's kills in $recheck_where one at a time,
# after the parallel workers have stopped: the local distributor in the
# scratch, nothing else of this run running, and a timeout from a unittest
# baseline measured now. A kill counts only if it repeats. Sets cr_status
# when the recheck cannot finish.
cr_recheck() {
    local n left t1 rc=0
    n=$(cr_count)
    cr_rechecked=$n
    [ "$n" -gt 0 ] || return 0
    left=$(cr_left)
    if [ "$left" = -1 ]; then
        cr_status="incomplete: the AA2_MUTATION_CR_MAX_SECS cap of ${cr_cap}s was spent before the kill recheck; $n kills were not rechecked and may be false"
        return 0
    fi
    modules_unchanged || fail_keep cosmic_ray_exec.log "Cosmic Ray left a named module mutated in the scratch"
    t1=$(date +%s.%N)
    if ! run_group "$OUT/recheck_baseline_unittest.log" "$REPO/app" "$TEST_PY" -m unittest "${test_modules[@]}"; then
        tail -n 30 "$OUT/recheck_baseline_unittest.log" >&2
        cr_status="failed: the unittest baseline before the kill recheck failed; $n kills were not rechecked; see recheck_baseline_unittest.log"
        return 0
    fi
    cr_recheck_baseline=$(elapsed "$t1")
    cr_recheck_timeout=$(cr_timeout_for "$cr_recheck_baseline")
    left=$(cr_left)
    if [ "$left" = -1 ]; then
        cr_status="incomplete: the AA2_MUTATION_CR_MAX_SECS cap of ${cr_cap}s was spent before the kill recheck; $n kills were not rechecked and may be false"
        return 0
    fi
    write_cr_toml "$OUT/cosmic-ray-recheck.toml" "$cr_recheck_timeout" 'name = "local"'
    # Keep each first-pass kill's output (it names the failing test), then
    # drop its result so exec runs it again.
    "$TOOLS_PY" - "$CRDB" "$FIRST_KILLS" "$recheck_scope" "$recheck_where" <<'PY'
import json, sqlite3, sys
db = sqlite3.connect(sys.argv[1])
rows = db.execute("select job_id, output from work_results where " + sys.argv[4]).fetchall()
with open(sys.argv[2], "w", encoding="utf-8") as f:
    json.dump({"scope": sys.argv[3], "kills": {job: output or "" for job, output in rows}}, f, indent=1)
db.executemany("delete from work_results where job_id = ?", [(job,) for job, _ in rows])
db.commit()
PY
    say "Cosmic Ray: rerunning the $n first-pass kills ($recheck_scope) one at a time; baseline now ${cr_recheck_baseline}s, timeout ${cr_recheck_timeout}s"
    t1=$(date +%s)
    run_group_capped "$left" "$OUT/cosmic_ray_recheck.log" "$cr_cwd" \
        "$TOOLS_BIN/cosmic-ray" exec "$OUT/cosmic-ray-recheck.toml" "$CRDB" || rc=$?
    cr_recheck_secs=$(( $(date +%s) - t1 ))
    if [ "$capped" = 1 ]; then
        # Stopped mid-mutant: the local distributor may have left the module edited.
        restore_modules
        cr_status="incomplete: stopped at the AA2_MUTATION_CR_MAX_SECS cap of ${cr_cap}s during the kill recheck"
    elif [ "$rc" != 0 ]; then
        tail -n 30 "$OUT/cosmic_ray_recheck.log" >&2
        cr_status="failed: cosmic-ray exec (kill recheck) exit $rc; see cosmic_ray_recheck.log"
    fi
    # The report writer compares the saved kills with the recheck and lists the flips.
}

if [ "$run_cr" = 1 ]; then
    cr_timeout=$(cr_timeout_for "$unittest_secs")
    mod_list=$(printf "'%s', " "${cr_mod_paths[@]}")
    # The test command. Cosmic Ray keeps only stdout, so 2>&1 keeps the
    # failing test's name and error. Cosmic Ray starts each test in a new
    # session, outside the group the wrapper stops at the cap; the parent-death
    # signal (Linux) ends the test when Cosmic Ray or its worker is gone.
    {
        echo '#!/usr/bin/env bash'
        echo '# Written by tools/mutation_changed.sh: the Cosmic Ray test command.'
        printf 'exec %q -c %q "$PPID" %q -m unittest %s 2>&1\n' "$TEST_PY" "
import ctypes, os, signal, sys
try:
    ctypes.CDLL(None, use_errno=True).prctl(1, signal.SIGKILL)  # PR_SET_PDEATHSIG
except (AttributeError, OSError):
    pass
if os.getppid() != int(sys.argv[1]):
    sys.exit(\"the Cosmic Ray process that started this test is gone\")
${cr_test_chdir}
os.execv(sys.argv[2], sys.argv[2:])
" "$TEST_PY" "${test_modules[*]}"
    } > "$OUT/run_tests.sh"
    chmod +x "$OUT/run_tests.sh"
    cr_status=ran
    t0=$(date +%s)
    # Parallel mode: one scratch copy per worker, each worker an http server
    # on 127.0.0.1 (cosmic-ray's own http-worker listens on every interface).
    worker_urls=
    worker_specs=()
    if [ "$cr_workers" -gt 0 ]; then
        ports=$("$TOOLS_PY" - "$cr_workers" <<'PY'
import socket, sys
socks = []
for _ in range(int(sys.argv[1])):
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    socks.append(s)
print(" ".join(str(s.getsockname()[1]) for s in socks))
for s in socks:
    s.close()
PY
)
        # Files the baseline and fermut wrote into the scratch (task locks,
        # logs, .coverage) are untracked. A hard-link copy would share each
        # one's inode across all workers: on 2026-12-17 every false kill on
        # routers/script.py was one test's flock on the scratch's
        # .task_ownership lock, held by another worker. Each worker starts
        # without them and makes its own.
        sgit ls-files -z --others > "$WORK/untracked" || fatal "cannot list the scratch's untracked files"
        i=0
        for port in $ports; do
            i=$((i + 1))
            wdir=$WORK/worker$i
            # Copy-on-write where the filesystem has it, else hard links, so N
            # copies cost no space. Cosmic Ray rewrites a module in place
            # (open "wt"), so each named module is always a private copy.
            if ! cp -a --reflink=always "$REPO" "$wdir" 2>/dev/null; then
                rm -rf "$wdir"
                cp -al "$REPO" "$wdir" || { keep_evidence; fatal "cannot copy the scratch for worker $i; logs kept in $report_dir"; }
            fi
            rm -rf "$wdir/.git"
            while IFS= read -r -d '' f; do
                rm -f "$wdir/$f"
            done < "$WORK/untracked"
            for rel in "${module_repo_paths[@]}"; do
                rm -f "$wdir/$rel"
                cp -p "$WORK/head/$rel" "$wdir/$rel"
            done
            mkdir -p "$wdir/tmp"
            worker_cwd=$wdir/app
            [ "$has_tools" = 1 ] && worker_cwd=$wdir
            start_group "$OUT/cosmic_ray_worker$i.log" "$worker_cwd" \
                env PYTHONPATH="$wdir/app:$wdir" TMPDIR="$wdir/tmp" "$TOOLS_PY" -c '
import sys
from aiohttp import web
from cosmic_ray.distribution.http import handle_mutate_and_test
app = web.Application()
app.add_routes([web.post("/", handle_mutate_and_test)])
web.run_app(app, host="127.0.0.1", port=int(sys.argv[1]))
' "$port"
            groups+=("$child")
            worker_specs+=("$port:$child")
            child=
            worker_urls="$worker_urls'http://127.0.0.1:$port', "
        done
        # Wait until every worker listens; name the first one that exits or
        # does not listen within 60 s.
        bad_worker=$("$TOOLS_PY" - "${worker_specs[@]}" <<'PY'
import os, socket, sys, time


def alive(pid):
    try:
        with open(f"/proc/{pid}/stat", encoding="ascii") as f:
            return f.read().rsplit(")", 1)[1].split()[0] != "Z"
    except FileNotFoundError:
        return not os.path.isdir("/proc/self") and _signal_alive(pid)


def _signal_alive(pid):
    try:
        os.kill(pid, 0)
    except OSError:
        return False
    return True


deadline = time.monotonic() + 60
for i, spec in enumerate(sys.argv[1:], 1):
    port, pid = map(int, spec.split(":"))
    while True:
        try:
            socket.create_connection(("127.0.0.1", port), timeout=1).close()
            break
        except OSError:
            if not alive(pid) or time.monotonic() > deadline:
                print(f"{i} {port}")
                sys.exit(1)
            time.sleep(0.2)
PY
) || {
            stop_workers
            read -r bad_i bad_port <<< "${bad_worker:-? ?}"
            fail_keep "cosmic_ray_worker$bad_i.log" "Cosmic Ray worker $bad_i (port $bad_port) exited or did not listen within 60s"
        }
        distributor="name = \"http\"

[cosmic-ray.distributor.http]
worker-urls = [${worker_urls%, }]"
    else
        distributor='name = "local"'
    fi
    write_cr_toml "$OUT/cosmic-ray.toml" "$cr_timeout" "$distributor"
    if ! run_group "$OUT/cosmic_ray_init.log" "$cr_cwd" "$TOOLS_BIN/cosmic-ray" init "$OUT/cosmic-ray.toml" "$CRDB"; then
        tail -n 30 "$OUT/cosmic_ray_init.log" >&2
        cr_status="failed: cosmic-ray init; see cosmic_ray_init.log"
    elif ! run_group "$OUT/cosmic_ray_filter.log" "$cr_cwd" "$TOOLS_BIN/cr-filter-git" --config "$OUT/cosmic-ray.toml" "$CRDB"; then
        tail -n 30 "$OUT/cosmic_ray_filter.log" >&2
        cr_status="failed: cr-filter-git; see cosmic_ray_filter.log"
    else
        planned=$("$TOOLS_PY" - "$CRDB" <<'PY'
import sqlite3, sys
db = sqlite3.connect(f"file:{sys.argv[1]}?mode=ro", uri=True)
print(db.execute("select count(*) from mutation_specs m left join work_results r using(job_id) "
                 "where r.job_id is null").fetchone()[0])
PY
)
        cr_estimate=$("$TOOLS_PY" -c "import sys; print(round(int(sys.argv[1]) * float(sys.argv[2]) / max(1, int(sys.argv[3]))))" \
            "$planned" "$unittest_secs" "$cr_workers")
        recheck_note=
        if [ "$cr_workers" -gt 0 ]; then
            recheck_note="; the serial kill recheck adds up to $("$TOOLS_PY" -c "import sys; print(round(int(sys.argv[1]) * float(sys.argv[2])))" "$planned" "$unittest_secs")s more"
        fi
        say "Cosmic Ray: $planned mutants to run; estimate ${cr_estimate}s ($planned x ${unittest_secs}s baseline / $(( cr_workers > 0 ? cr_workers : 1 )) worker(s))$recheck_note; cap ${cr_cap}s (0 = none)"
        if [ "$cr_cap" -gt 0 ] && [ "$cr_estimate" -gt "$cr_cap" ]; then
            say "WARNING: the estimate is over the cap; Cosmic Ray will stop at ${cr_cap}s with partial counts. Set AA2_MUTATION_CR_WORKERS on a many-core box, raise AA2_MUTATION_CR_MAX_SECS, or use AA2_MUTATION_TOOLS=fermut"
        fi
        exec_rc=0
        run_group_capped "$cr_cap" "$OUT/cosmic_ray_exec.log" "$cr_cwd" \
            "$TOOLS_BIN/cosmic-ray" exec "$OUT/cosmic-ray.toml" "$CRDB" || exec_rc=$?
        stop_workers
        if [ "$capped" = 1 ]; then
            # Stopped mid-mutant: the local distributor may have left the module edited.
            [ "$cr_workers" -gt 0 ] || restore_modules
            cr_status="incomplete: stopped at the AA2_MUTATION_CR_MAX_SECS cap of ${cr_cap}s"
            unchecked=$(cr_count)
            if [ "$unchecked" -gt 0 ]; then
                cr_status="$cr_status; its $unchecked $([ "$recheck_scope" = parallel ] && echo kills || echo 'timeout kills') were not rechecked and may be false"
            fi
        elif [ "$exec_rc" != 0 ]; then
            tail -n 30 "$OUT/cosmic_ray_exec.log" >&2
            cr_status="failed: cosmic-ray exec exit $exec_rc; see cosmic_ray_exec.log"
        else
            cr_recheck
        fi
    fi
    stop_workers
    cr_secs=$(( $(date +%s) - t0 ))
    modules_unchanged || fail_keep cosmic_ray_exec.log "Cosmic Ray left a named module mutated in the scratch"
fi

# --- Report. ---
note_args=()
for n in "${notes[@]}"; do
    note_args+=(--warn "$n")
done
report_rc=0
"$TOOLS_PY" "$HERE/mutation_changed_report.py" \
    --repo "$REPO" --fermut-json "$WORK/fermut.json" --cosmic-ray-db "$CRDB" \
    --fermut-status "$fermut_status" --cosmic-ray-status "$cr_status" "${note_args[@]}" \
    --cosmic-ray-first-kills "$FIRST_KILLS" \
    --base-ref "$BASE_REF" --merge-base "$merge_base" --head "$head_sha" \
    --tests "${test_modules[*]}" --fermut-version "$fermut_v" --cosmic-ray-version "$cr_v" \
    --times "unittest_baseline=${unittest_secs}s pytest_coverage_baseline=${pytest_secs}s fermut=${fermut_secs}s cosmic_ray=${cr_secs}s total=$(( $(date +%s) - start_all ))s cosmic_ray_timeout=${cr_timeout}s fermut_jobs=$jobs cosmic_ray_workers=$cr_workers cosmic_ray_estimate=${cr_estimate}s cosmic_ray_cap=${cr_cap}s cosmic_ray_recheck_scope=${recheck_scope:-n/a} cosmic_ray_kills_rechecked=$cr_rechecked cosmic_ray_recheck_baseline=${cr_recheck_baseline}s cosmic_ray_recheck_timeout=${cr_recheck_timeout}s cosmic_ray_recheck=${cr_recheck_secs}s" \
    --out "$OUT/report.txt" --json-out "$OUT/survivors.json" \
    "${modules[@]}" || report_rc=$?
case "$report_rc" in
    0|3) ;;
    *) keep_evidence; fatal "report generation failed (exit $report_rc); logs kept in $report_dir" ;;
esac

keep_evidence
cat "$OUT/report.txt"
say "report copied to: $report_dir"
case "$fermut_status $cr_status" in
    *failed:*) fatal "a tool failed; see the WARNING lines in $report_dir/report.txt" ;;
esac
if [ "$report_rc" = 3 ]; then
    say "exit 3: the report has WARNING lines; the counts are incomplete"
    exit 3
fi
exit 0
