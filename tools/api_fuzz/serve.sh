#!/usr/bin/env bash
# Inner stage of tools/api_fuzz/run.sh: start the scratch server under the
# runtime guard, filter the schema, run Schemathesis, stop the server.
# run.sh runs this inside its bwrap sandbox (sandbox.py), so the server and
# Schemathesis share a network namespace with only loopback, and the only
# writable folder is APIFUZZ_WORK. The server runs confined once more
# (sandbox.py confine) to its own folder, work/srv: it cannot write work/out,
# where the filter and Schemathesis write, nor signal this script or
# Schemathesis. Inputs come from the APIFUZZ_* variables run.sh exports and the
# read-only APIFUZZ_IN. work/srv is a size-limited tmpfs (sandbox.py --bounded),
# so the server's own files vanish with the sandbox: on exit this script copies
# the guard log to work/out with sandbox.py collect, which never follows a
# symlink and refuses a file over FILE_MAX. Exit 0 when the stage finished
# (whatever Schemathesis found), 2 on a tool error.
set -euo pipefail

server_pid=""
st_pid=""
stop() {
    local rc=$?
    trap - EXIT INT TERM HUP
    [ -z "$st_pid" ] || kill -TERM "$st_pid" 2>/dev/null || true
    if [ -n "$server_pid" ] && kill -0 "$server_pid" 2>/dev/null; then
        kill -TERM "$server_pid" 2>/dev/null || true
        for _ in $(seq 1 50); do kill -0 "$server_pid" 2>/dev/null || break; sleep 0.2; done
        kill -0 "$server_pid" 2>/dev/null && kill -KILL "$server_pid" 2>/dev/null
    fi
    if [ -n "${srv:-}" ] && ! "$APIFUZZ_PY" -I -B "$APIFUZZ_SANDBOX" collect "$srv" "$out" guard/guard.jsonl; then
        echo "api_fuzz: the guard log could not be copied safely" >&2
        [ "$rc" != 0 ] || rc=2
    fi
    exit "$rc"
}
trap stop EXIT
trap 'exit 130' INT
trap 'exit 143' TERM
trap 'exit 129' HUP

work="$APIFUZZ_WORK" tree="$APIFUZZ_TREE"
out="$work/out" srv="$work/srv"
# This stage (curl, the filter, Schemathesis) keeps its own files in work too.
export HOME="$work/home" TMPDIR="$work/tmp" XDG_CACHE_HOME="$work/cache" XDG_CONFIG_HOME="$work/xdg/config" \
    XDG_DATA_HOME="$work/xdg/data" XDG_STATE_HOME="$work/xdg/state"
cache="$srv/cache"
mkdir -p "$HOME" "$TMPDIR" "$XDG_CACHE_HOME" "$XDG_CONFIG_HOME" "$XDG_DATA_HOME" "$XDG_STATE_HOME" "$work/st" \
    "$cache/hf" "$cache/torch" "$srv/home" "$srv/tmp" "$srv/xdg/config" "$srv/xdg/data" "$srv/xdg/state" \
    "$srv/data" "$srv/guard"
port="$("$APIFUZZ_PY" -c 'import socket; s=socket.socket(); s.bind(("127.0.0.1", 0)); print(s.getsockname()[1])')"
(
    cd "$tree/app"
    exec "$APIFUZZ_PY" -I -B "$APIFUZZ_SANDBOX" confine "$srv" -- \
        env -u DBUS_SESSION_BUS_ADDRESS -u DBUS_SYSTEM_BUS_ADDRESS -u SSH_AUTH_SOCK -u GNOME_KEYRING_CONTROL \
        HIP_VISIBLE_DEVICES= ROCR_VISIBLE_DEVICES= CUDA_VISIBLE_DEVICES= \
        OPENBLAS_NUM_THREADS=1 \
        HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1 \
        HF_HOME="$cache/hf" XDG_CACHE_HOME="$cache" TORCH_HOME="$cache/torch" \
        HOME="$srv/home" TMPDIR="$srv/tmp" XDG_CONFIG_HOME="$srv/xdg/config" \
        XDG_DATA_HOME="$srv/xdg/data" XDG_STATE_HOME="$srv/xdg/state" \
        PYTHONPATH="$APIFUZZ_GUARD_DIR" PYTHONPYCACHEPREFIX="$cache/pycache" \
        AA2_APIFUZZ_GUARD_LOG="$srv/guard/guard.jsonl" \
        AA2_APIFUZZ_APP_DIR="$tree/app" AA2_APIFUZZ_GUARD_ARM="$out/guard.armed" AA2_APIFUZZ_LOCAL_DIR="$srv" \
        ALEXANDRIA_DATA_DIR="$srv/data" ALEXANDRIA_HOST=127.0.0.1 ALEXANDRIA_PORT="$port" \
        nice -n 19 "$APIFUZZ_PY" app.py
) >"$out/server.log" 2>&1 &
server_pid=$!
url="http://127.0.0.1:$port"
t0=$SECONDS
until curl -sf --max-time 5 -o "$out/openapi.json" "$url/openapi.json"; do
    kill -0 "$server_pid" 2>/dev/null || { echo "api_fuzz: server exited; see server.log in the output folder" >&2; exit 2; }
    [ $((SECONDS - t0)) -lt 120 ] || { echo "api_fuzz: server did not answer in 120 s" >&2; exit 2; }
    sleep 0.5
done
# Startup is over: from here the guard refuses threads, subprocesses and task starts.
echo "armed $(date +%s)" >"$out/guard.armed"
echo "api_fuzz: server PID $server_pid on $url ($((SECONDS - t0)) s); guard armed"

only=()
[ -z "$APIFUZZ_PLAN" ] || only=(--only "$APIFUZZ_PLAN")
"$APIFUZZ_PY" "$APIFUZZ_HELPER" filter "$out/openapi.json" "$APIFUZZ_IN/routes.json" "$out/openapi_filtered.json" \
    "$out/excluded_routes.txt" "${only[@]}" | tee "$out/filter.log"

kept="$(sed -n 's/^excluded [0-9]* kept \([0-9]*\).*/\1/p' "$out/filter.log")"
if [ "$kept" = "0" ]; then
    : >"$out/schemathesis.ndjson"
    st_rc=skipped st_secs=0
else
    st_t0=$SECONDS
    set +e
    # From work/st, so Hypothesis's example database starts empty every
    # run and is never written into the caller's checkout.
    cd "$work/st"
    nice -n 19 "$APIFUZZ_ST" run "$out/openapi_filtered.json" --url "$url" \
        --max-examples "$APIFUZZ_MAX_EXAMPLES" --seed "$APIFUZZ_SEED" --request-timeout 30 --continue-on-failure \
        --workers 1 --report ndjson,junit --report-dir "$out/st-report" --no-color >"$out/schemathesis.log" 2>&1 &
    st_pid=$!
    # `wait` returns at once on a signal, so the trap runs without waiting for st.
    wait "$st_pid"
    st_rc=$?
    st_pid=""
    set -e
    st_secs=$((SECONDS - st_t0))
    ndjson=("$out"/st-report/ndjson-*.ndjson)
    [ -f "${ndjson[0]}" ] || { echo "api_fuzz: Schemathesis wrote no ndjson (rc $st_rc); see schemathesis.log in the output folder" >&2; exit 2; }
    mv -f "${ndjson[0]}" "$out/schemathesis.ndjson"
    grep -E '^ +[0-9]+ generated|^Seed:' "$out/schemathesis.log" || true
fi
printf 'schemathesis_rc=%s\nschemathesis_seconds=%s\n' "$st_rc" "$st_secs" >"$out/serve.result"

# Stop the server here so its log and the guard log are complete before triage.
kill -TERM "$server_pid" 2>/dev/null || true
for _ in $(seq 1 50); do kill -0 "$server_pid" 2>/dev/null || break; sleep 0.2; done
kill -0 "$server_pid" 2>/dev/null && kill -KILL "$server_pid" 2>/dev/null
server_pid=""
exit 0
