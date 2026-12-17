#!/usr/bin/env bash
# Schemathesis route check: fuzz the app's safe HTTP routes at one commit.
#
#   tools/api_fuzz/run.sh [--commit REV] [--changed-against BASE] [--out DIR]
#                         [--max-examples N] [--seed N]
#   tools/api_fuzz/run.sh --setup        # create the pinned Schemathesis venv
#   tools/api_fuzz/run.sh --selftest     # offline checks, no Schemathesis
#
# It checks out REV (default HEAD) as a scratch detached worktree, scans its
# routes, and runs serve.sh inside one bwrap sandbox (sandbox.py): the whole
# filesystem read-only, user trees masked, the scratch folder the only writable
# place, and new user, PID, network (loopback only), IPC, UTS and cgroup
# namespaces. serve.sh starts the app on a free 127.0.0.1 port with GPUs
# hidden, an empty ALEXANDRIA_DATA_DIR, Hugging Face offline and the runtime
# guard (guard/) loaded, filters the OpenAPI schema with api_fuzz.py's rule and
# runs Schemathesis with a fixed seed. Its outputs are copied from the scratch
# folder to OUT and triaged into OUT/report.md. Without a working bwrap the run
# stops (exit 2); there is no weaker mode. Exit: 0 no findings, 1 findings,
# 2 tool error (including "unsafe route reached X" from the guard), 64 usage
# error. The sandbox is stopped by PID and the scratch tree removed on exit and
# on signals.
set -euo pipefail
unset GIT_DIR GIT_WORK_TREE GIT_EDITOR ARGV0

HERE="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)"
REPO="$(git -C "$HERE" rev-parse --show-toplevel)"
VENV="${AA2_APIFUZZ_VENV:-/var/tmp/aa2-apifuzz-venv}"
REQS="$REPO/app/requirements-apifuzz.txt"

usage() { echo "api_fuzz: $1 (see --help)" >&2; exit 64; }
commit=HEAD base="" out="" max_examples=25 seed=1217
while [ $# -gt 0 ]; do
    case "$1" in
        --commit|--changed-against|--out|--max-examples|--seed)
            [ $# -ge 2 ] && [ -n "$2" ] && [ "${2#--}" = "$2" ] || usage "$1 needs a value"
            case "$1" in
                --commit) commit="$2" ;;
                --changed-against) base="$2" ;;
                --out) out="$2" ;;
                --max-examples) max_examples="$2" ;;
                --seed) seed="$2" ;;
            esac
            shift 2 ;;
        --setup)
            command -v uv >/dev/null || { echo "api_fuzz: --setup needs uv" >&2; exit 2; }
            uv venv --python 3.10 "$VENV"
            VIRTUAL_ENV="$VENV" uv pip install -r "$REQS"
            exit 0 ;;
        --selftest)
            exec "$(cd "$REPO" && tools/regen_derived.sh --python)" "$HERE/api_fuzz.py" selftest ;;
        -h|--help) sed -n '2,22p' "$0"; exit 0 ;;
        *) usage "unknown argument $1" ;;
    esac
done
case "$max_examples$seed" in *[!0-9]*) usage "--max-examples and --seed take a number" ;; esac

ST="$VENV/bin/st"
[ -x "$ST" ] || { echo "api_fuzz: no Schemathesis at $ST; run tools/api_fuzz/run.sh --setup" >&2; exit 2; }
want="$(sed -n 's/^schemathesis==//p' "$REQS")"
have="$("$ST" --version 2>/dev/null | sed -n 's/.*version \([0-9.]*\).*/\1/p')"
[ "$have" = "$want" ] || { echo "api_fuzz: $ST is $have, want $want" >&2; exit 2; }
# regen_derived.sh asks git about the current folder, so ask from the checkout.
PY="$(cd "$REPO" && tools/regen_derived.sh --python)"
HELPER="$HERE/api_fuzz.py"

sha="$(git -C "$REPO" rev-parse --verify "$commit^{commit}")"
[ -z "$base" ] || base="$(git -C "$REPO" rev-parse --verify "$base^{commit}")"
[ -n "$out" ] || out="$(mktemp -d /var/tmp/aa2-apifuzz-out.XXXXXX)"
mkdir -p "$out"
out="$(cd -- "$out" && pwd -P)"
rm -f "$out/guard.jsonl" "$out/serve.result"
# Files serve.sh writes in the sandbox (scratch/out) and run.sh copies to OUT.
OUTPUTS=(server.log openapi.json openapi_filtered.json excluded_routes.txt filter.log schemathesis.log
         schemathesis.ndjson serve.result)

scratch="$(mktemp -d /var/tmp/aa2-apifuzz-scratch.XXXXXX)"
tree="$scratch/tree"
mkdir -p "$scratch/data" "$scratch/in" "$scratch/out" "$scratch/guard"
serve_pid=""
gitfile=""
wt=(git -C "$REPO" worktree)
git -C "$REPO" coworktree list >/dev/null 2>&1 && wt=(git -C "$REPO" coworktree)

# Copy the sandbox's outputs to OUT: regular files only, never through a symlink
# the sandboxed code may have planted in scratch.
copy_out() {
    local f src
    for f in "${OUTPUTS[@]}"; do
        src="$scratch/out/$f"
        if [ -f "$src" ] && [ ! -L "$src" ]; then cp --remove-destination -- "$src" "$out/$f"; fi
    done
    src="$scratch/guard/guard.jsonl"
    if [ -f "$src" ] && [ ! -L "$src" ]; then cp --remove-destination -- "$src" "$out/guard.jsonl"; fi
    return 0
}

cleanup() {
    local rc=$?
    trap - EXIT INT TERM HUP
    if [ -n "$serve_pid" ] && kill -0 "$serve_pid" 2>/dev/null; then
        # serve_pid is bwrap. Its sandbox has its own PID namespace and
        # --die-with-parent, so every process inside dies with it.
        kill -TERM "$serve_pid" 2>/dev/null || true
        for _ in $(seq 1 75); do kill -0 "$serve_pid" 2>/dev/null || break; sleep 0.2; done
        kill -0 "$serve_pid" 2>/dev/null && kill -KILL "$serve_pid" 2>/dev/null
        copy_out
    fi
    # The sandboxed server could write anything in scratch, including the tree's
    # .git file. Restore it before git reads it, and make every folder removable.
    if [ -n "$gitfile" ] && [ -d "$tree" ]; then
        rm -rf -- "$tree/.git"
        printf '%s\n' "$gitfile" >"$tree/.git"
    fi
    find "$scratch" -type d ! -perm -u=rwx -exec chmod u+rwx {} + 2>/dev/null || true
    # Remove only this run's own worktree; never prune other worktrees' records.
    if [ -d "$tree" ]; then
        "${wt[@]}" remove --force "$tree" >/dev/null 2>&1 || git -C "$REPO" worktree remove --force "$tree" >/dev/null 2>&1 || true
    fi
    rm -rf -- "$scratch"
    [ -d "$scratch" ] && echo "api_fuzz: could not remove $scratch" >&2
    exit "$rc"
}
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM
trap 'exit 129' HUP

t0=$SECONDS
echo "api_fuzz: commit $sha${base:+ (changed against $base)}; out $out"
"${wt[@]}" add --detach "$tree" "$sha" >"$out/worktree.log" 2>&1
gitfile="$(cat "$tree/.git")"
gitdir="$(git -C "$tree" rev-parse --path-format=absolute --git-common-dir)"

"$PY" "$HELPER" scan "$tree/app" "$out/routes.json"
plan=""
if [ -n "$base" ]; then
    "$PY" "$HELPER" changed "$REPO" "$base" "$sha" "$out/routes.json" "$out/changed_routes.json"
    plan="$out/changed_routes.json"
fi

# The sandbox sees OUT not at all: inputs go in scratch/in, outputs come back from scratch/out.
cp -- "$out/routes.json" "$scratch/in/routes.json"
[ -z "$plan" ] || { cp -- "$plan" "$scratch/in/changed_routes.json"; plan="$scratch/in/changed_routes.json"; }
network="none: server and Schemathesis run in one bwrap sandbox (network namespace with only loopback; filesystem read-only except the scratch folder)"
export APIFUZZ_OUT="$scratch/out" APIFUZZ_IN="$scratch/in" APIFUZZ_SCRATCH="$scratch" APIFUZZ_TREE="$tree" \
    APIFUZZ_GUARD_LOG="$scratch/guard/guard.jsonl" \
    APIFUZZ_PY="$PY" APIFUZZ_HELPER="$HELPER" APIFUZZ_ST="$ST" APIFUZZ_GUARD_DIR="$HERE/guard" \
    APIFUZZ_PLAN="$plan" APIFUZZ_SEED="$seed" APIFUZZ_MAX_EXAMPLES="$max_examples"
set +e
# sandbox.py checks the sandbox from inside, then execs bwrap (same PID) on serve.sh.
"$PY" -B "$HERE/sandbox.py" run "$scratch" --ro "$HERE" --ro "$gitdir" --python "$PY" --python "$VENV/bin/python" \
    -- bash "$HERE/serve.sh" &
serve_pid=$!
# `wait` returns at once on a signal, so the trap runs without waiting for the sandbox.
wait "$serve_pid"
serve_rc=$?
serve_pid=""
set -e
copy_out
[ "$serve_rc" = 0 ] || { echo "api_fuzz: serve stage failed (rc $serve_rc); see $out/server.log" >&2; exit 2; }

meta=("commit=$sha" "base=${base:-none (full run)}" "$(sed -n 's/^mode: /mode=/p' "$out/filter.log")"
      "seed=$seed" "max_examples=$max_examples" "schemathesis=$want" "routes=$(head -n 1 "$out/filter.log")"
      "network=$network")
while IFS= read -r line; do meta+=("$line"); done <"$out/serve.result"
meta+=("total_seconds=$((SECONDS - t0))")
st_rc="$(sed -n 's/^schemathesis_rc=//p' "$out/serve.result")"
kept="$(sed -n 's/^excluded [0-9]* kept \([0-9]*\).*/\1/p' "$out/filter.log")"
set +e
"$PY" "$HELPER" triage "$out/schemathesis.ndjson" "$out/server.log" "$out" \
    --routes "$out/routes.json" --guard "$out/guard.jsonl" --st-rc "$st_rc" --kept "$kept" "${meta[@]}"
rc=$?
set -e
[ "$rc" -le 2 ] || rc=2
echo "api_fuzz: report $out/report.md (exit $rc, $((SECONDS - t0)) s)"
exit "$rc"
