#!/usr/bin/env bash
# Schemathesis route check: fuzz the app's safe HTTP routes at one commit.
#
#   tools/api_fuzz/run.sh [--commit REV] [--changed-against BASE] [--out DIR]
#                         [--max-examples N] [--seed N]
#   tools/api_fuzz/run.sh --setup        # create the pinned Schemathesis venv
#   tools/api_fuzz/run.sh --selftest     # offline checks, no server, no Schemathesis
#
# It checks out REV (default HEAD) as a scratch detached worktree, starts the app
# there on a free 127.0.0.1 port with GPUs hidden and an empty ALEXANDRIA_DATA_DIR,
# filters the OpenAPI schema with api_fuzz.py's rule (no GPU, background, LLM,
# network or subprocess route), runs Schemathesis with a fixed seed, and triages
# the result into OUT/report.md. Exit: 0 no findings, 1 findings, 2 tool error.
# The server is stopped by PID and the scratch tree removed on exit and on signals.
set -euo pipefail
unset GIT_DIR GIT_WORK_TREE GIT_EDITOR ARGV0

HERE="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)"
REPO="$(git -C "$HERE" rev-parse --show-toplevel)"
VENV="${AA2_APIFUZZ_VENV:-/var/tmp/aa2-apifuzz-venv}"
REQS="$REPO/app/requirements-apifuzz.txt"

commit=HEAD base="" out="" max_examples=25 seed=1217
while [ $# -gt 0 ]; do
    case "$1" in
        --commit) commit="$2"; shift 2 ;;
        --changed-against) base="$2"; shift 2 ;;
        --out) out="$2"; shift 2 ;;
        --max-examples) max_examples="$2"; shift 2 ;;
        --seed) seed="$2"; shift 2 ;;
        --setup)
            command -v uv >/dev/null || { echo "api_fuzz: --setup needs uv" >&2; exit 2; }
            uv venv --python 3.10 "$VENV"
            VIRTUAL_ENV="$VENV" uv pip install -r "$REQS"
            exit 0 ;;
        --selftest)
            exec "$("$REPO/tools/regen_derived.sh" --python)" "$HERE/api_fuzz.py" selftest ;;
        -h|--help) sed -n '2,15p' "$0"; exit 0 ;;
        *) echo "api_fuzz: unknown argument $1" >&2; exit 2 ;;
    esac
done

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

scratch="$(mktemp -d /var/tmp/aa2-apifuzz-scratch.XXXXXX)"
tree="$scratch/tree"
data="$scratch/data"
mkdir -p "$data"
server_pid=""
st_pid=""
wt=(git -C "$REPO" worktree)
git -C "$REPO" coworktree list >/dev/null 2>&1 && wt=(git -C "$REPO" coworktree)

cleanup() {
    local rc=$?
    trap - EXIT INT TERM HUP
    [ -z "$st_pid" ] || kill -TERM "$st_pid" 2>/dev/null || true
    if [ -n "$server_pid" ] && kill -0 "$server_pid" 2>/dev/null; then
        kill -TERM "$server_pid" 2>/dev/null || true
        for _ in $(seq 1 50); do kill -0 "$server_pid" 2>/dev/null || break; sleep 0.2; done
        kill -0 "$server_pid" 2>/dev/null && kill -KILL "$server_pid" 2>/dev/null
    fi
    if [ -d "$tree" ]; then
        "${wt[@]}" remove --force "$tree" >/dev/null 2>&1 || git -C "$REPO" worktree remove --force "$tree" >/dev/null 2>&1 || true
    fi
    git -C "$REPO" worktree prune >/dev/null 2>&1 || true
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

port="$("$PY" -c 'import socket; s=socket.socket(); s.bind(("127.0.0.1", 0)); print(s.getsockname()[1])')"
(
    cd "$tree/app"
    exec env HIP_VISIBLE_DEVICES= ROCR_VISIBLE_DEVICES= CUDA_VISIBLE_DEVICES= \
        ALEXANDRIA_DATA_DIR="$data" ALEXANDRIA_HOST=127.0.0.1 ALEXANDRIA_PORT="$port" \
        nice -n 19 "$PY" app.py
) >"$out/server.log" 2>&1 &
server_pid=$!
url="http://127.0.0.1:$port"
for _ in $(seq 1 240); do
    curl -sf -o "$out/openapi.json" "$url/openapi.json" && break
    kill -0 "$server_pid" 2>/dev/null || { echo "api_fuzz: server exited; see $out/server.log" >&2; exit 2; }
    sleep 0.5
done
[ -s "$out/openapi.json" ] || { echo "api_fuzz: server did not answer in 120 s" >&2; exit 2; }
echo "api_fuzz: server PID $server_pid on $url ($((SECONDS - t0)) s)"

"$PY" "$HELPER" scan "$tree/app" "$out/routes.json"
only=()
if [ -n "$base" ]; then
    "$PY" "$HELPER" changed "$REPO" "$base" "$sha" "$out/routes.json" "$out/changed_routes.json"
    only=(--only "$out/changed_routes.json")
fi
"$PY" "$HELPER" filter "$out/openapi.json" "$out/routes.json" "$out/openapi_filtered.json" \
    "$out/excluded_routes.txt" "${only[@]}" | tee "$out/filter.log"

kept="$(sed -n 's/^excluded [0-9]* kept \([0-9]*\).*/\1/p' "$out/filter.log")"
meta=("commit=$sha" "base=${base:-none (full run)}" "seed=$seed" "max_examples=$max_examples"
      "schemathesis=$want" "routes=$(head -n 1 "$out/filter.log")")
if [ "$kept" = "0" ]; then
    : >"$out/schemathesis.ndjson"
    st_rc=skipped st_secs=0
else
    st_t0=$SECONDS
    set +e
    nice -n 19 "$ST" run "$out/openapi_filtered.json" --url "$url" \
        --max-examples "$max_examples" --seed "$seed" --request-timeout 30 --continue-on-failure --workers 1 \
        --report ndjson,junit --report-dir "$out/st-report" --no-color >"$out/schemathesis.log" 2>&1 &
    st_pid=$!
    # `wait` returns at once on a signal, so the trap runs without waiting for st.
    wait "$st_pid"
    st_rc=$?
    st_pid=""
    set -e
    st_secs=$((SECONDS - st_t0))
    ndjson=("$out"/st-report/ndjson-*.ndjson)
    [ -f "${ndjson[0]}" ] || { echo "api_fuzz: Schemathesis wrote no ndjson (rc $st_rc); see $out/schemathesis.log" >&2; exit 2; }
    mv -f "${ndjson[0]}" "$out/schemathesis.ndjson"
    grep -E '^ +[0-9]+ generated|^Seed:' "$out/schemathesis.log" || true
fi

# Stop the server first so its log is complete before triage reads it.
kill -TERM "$server_pid" 2>/dev/null || true
for _ in $(seq 1 50); do kill -0 "$server_pid" 2>/dev/null || break; sleep 0.2; done
meta+=("schemathesis_rc=$st_rc" "schemathesis_seconds=$st_secs" "total_seconds=$((SECONDS - t0))")
set +e
"$PY" "$HELPER" triage "$out/schemathesis.ndjson" "$out/server.log" "$out" "${meta[@]}"
rc=$?
set -e
[ "$rc" -le 1 ] || rc=2
echo "api_fuzz: report $out/report.md (exit $rc, $((SECONDS - t0)) s)"
exit "$rc"
