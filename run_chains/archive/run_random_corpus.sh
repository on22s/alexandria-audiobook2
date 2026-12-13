#!/usr/bin/env bash
# run_random_corpus.sh — verify ROCm pipeline on 3 random book pairs.

set -u
: "${HF_TOKEN:?Set HF_TOKEN in the environment before running this corpus test}"

SCRIPT_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" &> /dev/null && pwd)
source "$SCRIPT_DIR/../lib/stage.sh" || exit 1
AUDIO_DIR=${AUDIO_DIR:?Set AUDIO_DIR to the audiobook directory}
SOURCE_DIR=${SOURCE_DIR:?Set SOURCE_DIR to the source-book directory}
OUT_DIR="$SCRIPT_DIR/random_test_output"
MODEL="Qwen2.5-14B-Instruct-Q6_K.gguf"
mkdir -p "$OUT_DIR"

source "$SCRIPT_DIR/../lib/local_books.sh" || exit 1
PAIRS=()
for id in local_book_b local_book_h local_book_a; do
    pair=$(get_local_pair "$SCRIPT_DIR/../.." "$id") || exit 1
    PAIRS+=("$pair")
done

start_epoch=$(date +%s)
i=0
for pair in "${PAIRS[@]}"; do
    i=$((i+1))
    audio="${pair%%|*}"
    source="${pair#*|}"
    stem=$(basename "$audio" | sed 's/\.[^.]*$//')
    output="$OUT_DIR/dataset.zip"

    echo ""
    echo "═════════════════════════════════════════════════════════════════"
    echo "[$i/${#PAIRS[@]}] $stem"
    echo "  audio  : $audio"
    echo "  source : $source"
    echo "═════════════════════════════════════════════════════════════════"

    # Running with --limit 5 to keep the test fast but verify the full GPU handoff
    "$SCRIPT_DIR/../../run_with_restart.sh" \
        --audio "$audio" \
        --model "$MODEL" \
        --source "$source" \
        --output "$output" \
        --limit 5 \
        --diarize \
        --hf-token "$HF_TOKEN" \
        --lang en

    rc=$?
    if (( rc == 130 )); then
        exit 130
    fi
    STAGE_TOTAL=$((STAGE_TOTAL + 1))
    record_stage_result "corpus_$i" "$rc"
done

stage_summary random_corpus || exit "$?"
elapsed=$(( $(date +%s) - start_epoch ))
echo ""
echo "Random corpus test complete in $(( elapsed / 60 ))m."
