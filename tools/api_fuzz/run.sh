#!/usr/bin/env bash
# Schemathesis route check: fuzz the app's safe HTTP routes at one commit.
#
#   tools/api_fuzz/run.sh [--commit REV] [--changed-against BASE] [--out DIR]
#                         [--max-examples N] [--seed N]
#   tools/api_fuzz/run.sh --setup        # create the pinned Schemathesis venv
#   tools/api_fuzz/run.sh --selftest     # offline checks, no Schemathesis
#
# It checks out REV (default HEAD) as a scratch detached worktree, scans its
# routes, and runs serve.sh: the app on a free 127.0.0.1 port with GPUs hidden,
# an empty ALEXANDRIA_DATA_DIR, Hugging Face offline, caches in the scratch
# folder, the runtime guard (guard/) loaded, and no network at all when
# `unshare -rn` works. serve.sh filters the OpenAPI schema with api_fuzz.py's
# rule and runs Schemathesis with a fixed seed. The result is triaged into
# OUT/report.md. Exit: 0 no findings, 1 findings, 2 tool error (including
# "unsafe route reached X" from the guard), 64 usage error. The server is
# stopped by PID and the scratch tree removed on exit and on signals.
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
            exec "$("$REPO/tools/regen_derived.sh" --python)" "$HERE/api_fuzz.py" selftest ;;
        -h|--help) sed -n '2,18p' "$0"; exit 0 ;;
        *) usage "unknown argument $1" ;;
    esac
done
case "$max_examples$seed" in *[!0-9]*) usage "--max-examples and --seed take a number" ;; esac

ST="$VENV/bin/st"
[ -x "$ST" ] || { echo "api_fuzz: no Schemathesis at $ST; run tools/api_fuzz/run.sh --setup" >&2; exit 2; }
want="$(sed -n 's/^schemathesis==//p' "$REQS")"
have="$("$ST" --version 2>/dev/null | sed -n 's/.*version \([0-9.]*\).*/\1/p')"
[ "$have" = "$want" ] || { echo "api_fuzz: $ST is $have, want $want" >&2; exit 2; }
PY="$("$REPO/tools/regen_derived.sh" --python)"
HELPER="$HERE/api_fuzz.py"

sha="$(git -C "$REPO" rev-parse --verify "$commit^{commit}")"
[ -z "$base" ] || base="$(git -C "$REPO" rev-parse --verify "$base^{commit}")"
[ -n "$out" ] || out="$(mktemp -d /var/tmp/aa2-apifuzz-out.XXXXXX)"
mkdir -p "$out"
out="$(cd -- "$out" && pwd -P)"
rm -f "$out/guard.jsonl" "$out/serve.result"

scratch="$(mktemp -d /var/tmp/aa2-apifuzz-scratch.XXXXXX)"
tree="$scratch/tree"
mkdir -p "$scratch/data"
serve_pid=""
wt=(git -C "$REPO" worktree)
git -C "$REPO" coworktree list >/dev/null 2>&1 && wt=(git -C "$REPO" coworktree)

cleanup() {
    local rc=$?
    trap - EXIT INT TERM HUP
    if [ -n "$serve_pid" ] && kill -0 "$serve_pid" 2>/dev/null; then
        # serve.sh stops the server and Schemathesis in its own trap.
        kill -TERM "$serve_pid" 2>/dev/null || true
        for _ in $(seq 1 75); do kill -0 "$serve_pid" 2>/dev/null || break; sleep 0.2; done
        kill -0 "$serve_pid" 2>/dev/null && kill -KILL "$serve_pid" 2>/dev/null
    fi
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

"$PY" "$HELPER" scan "$tree/app" "$out/routes.json"
plan=""
if [ -n "$base" ]; then
    "$PY" "$HELPER" changed "$REPO" "$base" "$sha" "$out/routes.json" "$out/changed_routes.json"
    plan="$out/changed_routes.json"
fi

# No network at all when an unprivileged user + network namespace is allowed.
netns=0 network="host network (unshare -rn is not available here); the runtime guard still refuses non-loopback sockets"
if unshare -rn true 2>/dev/null; then
    netns=1 network="none: server and Schemathesis run in an unshare -rn namespace with only loopback"
fi
serve=(bash "$HERE/serve.sh")
[ "$netns" = 0 ] || serve=(unshare -rn bash "$HERE/serve.sh")
export APIFUZZ_OUT="$out" APIFUZZ_SCRATCH="$scratch" APIFUZZ_TREE="$tree" APIFUZZ_NETNS="$netns" \
    APIFUZZ_PY="$PY" APIFUZZ_HELPER="$HELPER" APIFUZZ_ST="$ST" APIFUZZ_GUARD_DIR="$HERE/guard" \
    APIFUZZ_PLAN="$plan" APIFUZZ_SEED="$seed" APIFUZZ_MAX_EXAMPLES="$max_examples"
set +e
"${serve[@]}" &
serve_pid=$!
# `wait` returns at once on a signal, so the trap runs without waiting for serve.sh.
wait "$serve_pid"
serve_rc=$?
serve_pid=""
set -e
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
