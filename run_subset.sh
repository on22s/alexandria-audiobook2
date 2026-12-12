#!/usr/bin/env bash
# Copy run_subset.example.list to run_subset.local.list beside this script.
# Use literal paths. Relative paths start in AUDIO_DIR and SOURCE_DIR.

set -u

SCRIPT_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" &> /dev/null && pwd)
source "$SCRIPT_DIR/run_chains/lib/subset_outputs.sh" || exit 1
OUT_DIR="$SCRIPT_DIR/test_corpus_output"
MODEL="Qwen2.5-14B-Instruct-Q6_K.gguf"
FALLBACK="Gemma-4-E4B-Uncensored-HauhauCS-Aggressive-Q8_K_P.gguf"

list="$SCRIPT_DIR/run_subset.local.list"
if [[ ! -f "$list" ]] || ! mapfile -t pairs < "$list" || (( ${#pairs[@]} == 0 )); then
    echo "Provide run_subset.local.list with one wav|source pair per line. See run_subset.example.list." >&2
    exit 1
fi

# Check the entire list before starting the first worker.
audios=()
sources=()
stems=()
outputs=()
declare -A output_lines=()
invalid_inputs=()
for index in "${!pairs[@]}"; do
    line=$((index + 1))
    pair=${pairs[index]}
    pair=${pair#$'\xef\xbb\xbf'}
    while [[ $pair == *$'\r' ]]; do
        pair=${pair%$'\r'}
    done
    if [[ $pair =~ ^[[:space:]]*(\#|$) ]]; then
        continue
    fi

    # read -r trims only the outer spaces and tabs. Keep shell syntax literal.
    IFS=$' \t' read -r audio <<< "${pair%%|*}"
    IFS=$' \t' read -r source <<< "${pair#*|}"
    if [[ $pair != *'|'* || $source = *'|'* || ! $audio =~ [^[:space:]] || ! $source =~ [^[:space:]] ]]; then
        invalid_inputs+=("Invalid run_subset.local.list line $line. Expected wav|source. '|' cannot appear in a path.")
        continue
    fi
    for field in audio source; do
        if [[ ${!field} != /* ]]; then
            if [[ $field == audio ]]; then
                directory=${AUDIO_DIR:-}
            else
                directory=${SOURCE_DIR:-}
            fi
            if [[ -z $directory ]]; then
                invalid_inputs+=("Invalid run_subset.local.list line $line $field. Set ${field^^}_DIR.")
                continue
            fi
            printf -v "$field" '%s/%s' "$directory" "${!field}"
        fi
        if [[ ! -f ${!field} || ! -r ${!field} ]]; then
            invalid_inputs+=("Invalid run_subset.local.list line $line $field. Expected a readable file.")
        fi
    done
    stem=$(basename -- "$audio" | sed 's/\.[^.]*$//')
    if [[ -z $stem ]]; then
        invalid_inputs+=("Invalid run_subset.local.list line $line audio. Empty output stem.")
        continue
    fi
    name="$OUT_DIR/dataset_${stem}.zip"
    if [[ -n ${output_lines[$name]:-} ]]; then
        invalid_inputs+=("Duplicate output on lines ${output_lines[$name]} and $line.")
        continue
    fi
    output_lines[$name]=$line
    audios+=("$audio")
    sources+=("$source")
    stems+=("$stem")
    outputs+=("$name")
done
if (( ${#invalid_inputs[@]} )); then
    printf '%s\n' "${invalid_inputs[@]}" >&2
    exit 1
fi
count=${#audios[@]}
if (( count == 0 )); then
    echo "Provide at least one wav|source pair in run_subset.local.list." >&2
    exit 1
fi

mkdir -p "$OUT_DIR" || exit 1
if ! rm -f -- "$OUT_DIR/DONE.flag" "$OUT_DIR/ABORTED.flag"; then
    echo "Could not clear previous subset status; refusing to start." >&2
    exit 1
fi

notify() {
    # Best-effort desktop notification + audible bell. Failures are ignored
    # so the wrapper still completes if the desktop session is gone.
    local title="$1"; local body="$2"
    notify-send --app-name "Alexandria subset" -u normal "$title" "$body" 2>/dev/null || true
    printf '\a' >&2
}

start_epoch=$(date +%s)
for ((i=1; i<=count; i++)); do
    audio=${audios[i-1]}
    source=${sources[i-1]}
    stem=${stems[i-1]}
    output=${outputs[i-1]}

    echo ""
    echo "═════════════════════════════════════════════════════════════════"
    echo "[$i/$count] $stem"
    echo "  audio  : $audio"
    echo "  source : $source"
    echo "  output : $output"
    echo "═════════════════════════════════════════════════════════════════"

    "$SCRIPT_DIR/run_with_restart.sh" \
        --audio "$audio" \
        --model "$MODEL" \
        --fallback-model "$FALLBACK" \
        --source "$source" \
        --output "$output" \
        --chunk-size 10.0 \
        --lang en

    rc=$?
    if (( rc == 130 )); then
        echo ""
        echo "Wrapper exited 130 (user aborted). Stopping subset run."
        echo "Stopped after $i/$count" > "$OUT_DIR/ABORTED.flag"
        notify "Alexandria subset aborted" "Stopped after $i/$count books. See $OUT_DIR/"
        exit 130
    fi
    if (( rc != 0 )); then
        echo "Wrapper failed for book $i (exit $rc)." >&2
        exit "$rc"
    fi
done

elapsed=$(( $(date +%s) - start_epoch ))
hrs=$(( elapsed / 3600 ))
mins=$(( (elapsed % 3600) / 60 ))
echo ""
echo "All $count runs complete in ${hrs}h ${mins}m."

# Sentinel + notification so the user knows it's done without polling tmux.
if ! {
    echo "Completed: $(date -Iseconds)"
    echo "Elapsed:   ${hrs}h ${mins}m"
    echo "Books:     $count"
    echo "Outputs:"
    print_subset_outputs "$OUT_DIR"
} > "$OUT_DIR/DONE.flag"; then
    rm -f -- "$OUT_DIR/DONE.flag"
    echo "Could not record subset outputs." >&2
    exit 1
fi

notify "Alexandria subset complete" "$count books done in ${hrs}h ${mins}m. See $OUT_DIR/"
