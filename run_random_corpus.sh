#!/usr/bin/env bash
# run_random_corpus.sh — verify ROCm pipeline on 3 random book pairs.

set -u

SCRIPT_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" &> /dev/null && pwd)
OUT_DIR="$SCRIPT_DIR/random_test_output"
MODEL="Qwen2.5-14B-Instruct-Q6_K.gguf"
mkdir -p "$OUT_DIR"

PAIRS=(
    "/home/fakemitch/Desktop/New folder/local_book_b_alt_pair|/home/fakemitch/Desktop/books/local_book_b_pair"
    "/home/fakemitch/Desktop/New folder/local_book_h_pair|/home/fakemitch/Desktop/books/local_book_h_pair"
    "/home/fakemitch/Desktop/New folder/local_book_a_pair|/home/fakemitch/Desktop/books/local_book_a_pair"
)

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
    "$SCRIPT_DIR/run_with_restart.sh" \
        --audio "$audio" \
        --model "$MODEL" \
        --source "$source" \
        --output "$output" \
        --limit 5 \
        --diarize \
        --hf-token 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 \
        --lang en

    rc=$?
    if (( rc == 130 )); then
        exit 130
    fi
done

elapsed=$(( $(date +%s) - start_epoch ))
echo ""
echo "Random corpus test complete in $(( elapsed / 60 ))m."
