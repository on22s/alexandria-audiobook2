#!/usr/bin/env bash
# Schemathesis route check: fuzz the app's safe HTTP routes at one commit.
#
#   tools/api_fuzz/run.sh [--commit REV] [--changed-against BASE] [--out DIR]
#                         [--max-examples N] [--seed N]
#   tools/api_fuzz/run.sh --setup        # create the pinned Schemathesis venv
#   tools/api_fuzz/run.sh --selftest     # self-test, and run.sh against an attacking server
#
# It checks out REV (default HEAD) as a scratch detached worktree, scans its
# routes, and runs serve.sh inside one bwrap sandbox (sandbox.py): the whole
# filesystem read-only, user trees masked, the scratch folder and its worktree
# read-only, only scratch/work writable (Landlock), no Unix sockets (seccomp),
# and new user, PID, network (loopback only), IPC, UTS and cgroup namespaces,
# under a systemd scope with memory, swap, task and CPU ceilings (and the readers
# of its output under a scope of their own).
# serve.sh starts the app on a free 127.0.0.1 port with GPUs hidden, an empty
# ALEXANDRIA_DATA_DIR, Hugging Face offline and the runtime guard (guard/)
# loaded, filters the OpenAPI schema with api_fuzz.py's rule and runs
# Schemathesis with a fixed seed. Its outputs are copied from scratch/work to
# OUT and triaged into OUT/report.md. Without bwrap, Landlock or the scope the
# run stops (exit 2); there is no weaker mode. Exit: 0 no findings, 1 findings,
# 2 tool error (including "unsafe route reached X" from the guard), 64 usage
# error. The sandbox is stopped by PID; the scratch tree is removed on exit and
# on signals only if every path in it still matches what was recorded before
# the sandbox started (else exit 2 and nothing is removed).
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
            exec "$(cd "$REPO" && tools/regen_derived.sh --python)" "$HERE/api_fuzz.py" selftest --e2e ;;
        -h|--help) sed -n '2,26p' "$0"; exit 0 ;;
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
# Files the sandbox writes, relative to the scratch folder; run.sh copies them to OUT.
# serve.sh copies the guard log out of the server's tmpfs into work/out.
OUTPUTS=(work/out/server.log work/out/openapi.json work/out/openapi_filtered.json work/out/excluded_routes.txt
         work/out/filter.log work/out/schemathesis.log work/out/schemathesis.ndjson work/out/serve.result
         work/out/guard.jsonl)
# A file left from an earlier run in OUT must never stand in for one this run did not deliver.
for f in "${OUTPUTS[@]}" sandbox_probe.json report.md summary.json; do rm -f "$out/${f##*/}"; done
# Nothing outside the sandbox trusts a path the sandbox can write: sandbox.py copies
# the outputs through descriptors that never follow a symlink, and removes the scratch
# folder only if every path it recorded before the sandbox started is unchanged.
SANDBOX=("$PY" -I -B "$HERE/sandbox.py")
# What reads the sandbox's output on this side (collect, the triage) runs under its own systemd scope: a memory
# ceiling, no swap, an idle CPU weight. Without it the run stops (exit 2).
READER=("${SANDBOX[@]}" limit reader --)

scratch="$(mktemp -d /var/tmp/aa2-apifuzz-scratch.XXXXXX)"
tree="$scratch/tree"
work="$scratch/work"
mkdir -p "$scratch/in" "$work/out" "$work/srv"
serve_pid=""

cleanup() {
    local rc=$?
    trap - EXIT INT TERM HUP
    if [ -n "$serve_pid" ] && kill -0 "$serve_pid" 2>/dev/null; then
        # serve_pid is bwrap. Its sandbox has its own PID namespace and
        # --die-with-parent, so every process inside dies with it.
        kill -TERM "$serve_pid" 2>/dev/null || true
        for _ in $(seq 1 75); do kill -0 "$serve_pid" 2>/dev/null || break; sleep 0.2; done
        kill -0 "$serve_pid" 2>/dev/null && kill -KILL "$serve_pid" 2>/dev/null
        "${READER[@]}" "${SANDBOX[@]}" collect "$scratch" "$out" "${OUTPUTS[@]}" || true
    fi
    # Removes only this run's own worktree and scratch folder, never another worktree's record.
    if ! "${SANDBOX[@]}" cleanup "$scratch" "$REPO"; then
        echo "api_fuzz: cleanup refused or failed (exit 2)" >&2
        rc=2
    fi
    exit "$rc"
}
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM
trap 'exit 129' HUP

t0=$SECONDS
echo "api_fuzz: commit $sha${base:+ (changed against $base)}; out $out; scratch $scratch"
wt=(git -C "$REPO" worktree)
git -C "$REPO" coworktree list >/dev/null 2>&1 && wt=(git -C "$REPO" coworktree)
"${wt[@]}" add --detach "$tree" "$sha" >"$out/worktree.log" 2>&1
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
# A scorer's audit hook may live anywhere: the sandbox sees a read-only copy.
if [ -n "${AA2_APIFUZZ_CHAIN_SITE:-}" ]; then
    cp -- "$AA2_APIFUZZ_CHAIN_SITE" "$scratch/in/chain_site.py"
    export AA2_APIFUZZ_CHAIN_SITE="$scratch/in/chain_site.py"
fi
network="none: server and Schemathesis run in one bwrap sandbox (network namespace with only loopback, no Unix sockets; filesystem read-only except the work folder)"
export APIFUZZ_WORK="$work" APIFUZZ_IN="$scratch/in" APIFUZZ_TREE="$tree" APIFUZZ_SANDBOX="$HERE/sandbox.py" \
    APIFUZZ_PY="$PY" APIFUZZ_HELPER="$HELPER" APIFUZZ_ST="$ST" APIFUZZ_GUARD_DIR="$HERE/guard" \
    APIFUZZ_PLAN="$plan" APIFUZZ_SEED="$seed" APIFUZZ_MAX_EXAMPLES="$max_examples"
# Last step before the sandbox: record what cleanup may later remove.
"${SANDBOX[@]}" record "$scratch"
set +e
# sandbox.py closes inherited descriptors, checks the sandbox from inside, then execs
# bwrap (same PID) on serve.sh.
"${SANDBOX[@]}" run "$scratch" --work "$work" --bounded "$work/srv" --ro "$HERE" --ro "$gitdir" --python "$PY" \
    --python "$VENV/bin/python" --report "$out/sandbox_probe.json" -- bash "$HERE/serve.sh" </dev/null &
serve_pid=$!
# `wait` returns at once on a signal, so the trap runs without waiting for the sandbox.
wait "$serve_pid"
serve_rc=$?
serve_pid=""
"${READER[@]}" "${SANDBOX[@]}" collect "$scratch" "$out" "${OUTPUTS[@]}"
collect_rc=$?
set -e
if [ "$serve_rc" != 0 ]; then
    where="the console above"
    for f in server.log schemathesis.log; do [ ! -f "$out/$f" ] || where="$where, $out/$f"; done
    echo "api_fuzz: serve stage failed (rc $serve_rc); see $where" >&2
    exit 2
fi
if [ "$collect_rc" != 0 ]; then
    echo "api_fuzz: the sandbox's outputs could not all be copied safely (see the console above)" >&2
    exit 2
fi
# The files the triage reads must come from this run (a server can chmod them so collect cannot read them).
for f in server.log filter.log serve.result schemathesis.ndjson; do
    [ -f "$out/$f" ] || { echo "api_fuzz: this run delivered no $f" >&2; exit 2; }
done

meta=("commit=$sha" "base=${base:-none (full run)}" "$(sed -n 's/^mode: /mode=/p' "$out/filter.log")"
      "seed=$seed" "max_examples=$max_examples" "schemathesis=$want" "routes=$(head -n 1 "$out/filter.log")"
      "network=$network")
while IFS= read -r line; do meta+=("$line"); done <"$out/serve.result"
meta+=("total_seconds=$((SECONDS - t0))")
st_rc="$(sed -n 's/^schemathesis_rc=//p' "$out/serve.result")"
kept="$(sed -n 's/^excluded [0-9]* kept \([0-9]*\).*/\1/p' "$out/filter.log")"
set +e
"${READER[@]}" "$PY" "$HELPER" triage "$out/schemathesis.ndjson" "$out/server.log" "$out" \
    --routes "$out/routes.json" --guard "$out/guard.jsonl" --st-rc "$st_rc" --kept "$kept" "${meta[@]}"
rc=$?
set -e
if [ "$rc" -gt 2 ]; then
    echo "api_fuzz: the triage stopped with rc $rc (137: killed, as at its memory ceiling); tool error" >&2
    rc=2
fi
echo "api_fuzz: report $out/report.md (exit $rc, $((SECONDS - t0)) s)"
exit "$rc"
