#!/usr/bin/env bash
# The tight-vs-random selection experiment, across every eligible dataset.
#
# SIX LINES PER GATE, NOT TWENTY. LoRA generation runs at 0.30x real-time on
# this card - 29.5s for one line, measured - so a 20-line gate costs ~10 min and
# the full sweep came to ~25 hours for a single seed. Six is the identity
# gate's own calibrated default and brings one pass inside a night. Breadth
# across 59 books beats depth on 20 of them: this project's standing weakness
# is findings that rest on too few books.
#
# Breadth first: the seed loop is OUTER, so one pass covers every book before
# any book gets a second seed. If the night runs out, what exists is a wide
# result rather than a deep one on the first few - and this project's standing
# weakness is that findings rest on too few books.
#
# Resume only from verified selection gates. Never write "rc=$?" after a
# command substitution - $(date) resets $? (see the repo lint).
set -u
R="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$R" || exit 1
ZIPS="${ALEXANDRIA_ZIPS_DIR:-$HOME/Desktop/zips2}"
WORK="$R/ab_test_runtime/tight_selection"
LIST="$R/ab_test_runtime/tight_selection_books.json"

MAIN="$(git -C "$R" worktree list --porcelain 2>/dev/null | head -1 | awk '{print $2}')"
PY="$R/app/env/bin/python"; [ -x "$PY" ] || PY="$MAIN/app/env/bin/python"
[ -x "$PY" ] || { echo "no interpreter" >&2; exit 1; }
source "$R/run_chains/lib/local_books.sh" || exit 1
rows=$(get_local_dataset_rows "$R" "$LIST" "$PY") || exit 1
EMB="$R/dedup_analysis/embeddings_cache.pkl"
[ -s "$EMB" ] || EMB="$MAIN/dedup_analysis/embeddings_cache.pkl"
[ -s "$EMB" ] || { echo "no embedding cache" >&2; exit 1; }
# The ECAPA scorer runs under the sibling repo's interpreter, and the gate
# derives that path from its OWN location - which from a worktree points at a
# directory that does not exist, so every gate reported NOT MEASURED. Name it.
export ALEXANDRIA_SIBLING_PYTHON="${ALEXANDRIA_SIBLING_PYTHON:-/home/fakemitch/pinokio/api/alexandria-audiobook.git/app/env/bin/python}"
[ -x "$ALEXANDRIA_SIBLING_PYTHON" ] || {
    echo "no speechbrain interpreter at $ALEXANDRIA_SIBLING_PYTHON" >&2; exit 1; }
echo "interpreter: $PY"; echo "embeddings: $EMB"
echo "ecapa: $ALEXANDRIA_SIBLING_PYTHON"

GATE_LINES=6
EPOCHS=6; LR=1e-06; RANK=64; ALPHA=128; ACC=8

train_and_gate() {
    local tag="$1" gate_tag="$2" arm="$3"
    local data="$WORK/$tag/$arm" out="$WORK/$tag/$arm/adapter"
    local art="$R/ab_test_runtime/experiments/tight_gate__${gate_tag}__${arm}.json"
    if [ ! -f "$out/adapter_model.safetensors" ]; then
        "$PY" -u app/train_lora.py --data_dir "$data" --output_dir "$out" \
            --epochs "$EPOCHS" --lr "$LR" --lora_r "$RANK" \
            --lora_alpha "$ALPHA" --gradient_accumulation_steps "$ACC" \
            > "/tmp/tw_${tag}_${arm}_train.log" 2>&1
        local trc=$?; local ts; ts="$(date -Is)"
        echo "[$ts] TRAIN $tag/$arm rc=$trc"
        [ -f "$out/adapter_model.safetensors" ] || { echo "  no adapter"; return 0; }
    fi
    "$PY" -u app/experiments/verify_adapter_identity.py --adapter "$out" \
        --dataset "$data" --lines "$GATE_LINES" --out "$art" \
        > "/tmp/tw_${gate_tag}_${arm}_gate.log" 2>&1
    local grc=$?; local gs; gs="$(date -Is)"
    echo "[$gs] GATE  $gate_tag/$arm rc=$grc"
    return 0
}

mapfile -t ENTRIES < <(printf '%s' "$rows")
echo "datasets: ${#ENTRIES[@]}"

# SEED 1 ONLY. Seed 2 was stopped on 2026-09-05 so the middle arm could take
# the card first: a third point on the curve answers a new question, where a
# second seed adds repeats to one already at p=0.0007. This finisher completes
# the handful of books seed 1 did not reach.
failures=0
for seed in 20260905; do
    for entry in "${ENTRIES[@]}"; do
        IFS=$'\t' read -r dataset zip book <<< "$entry"
        plan=$("$PY" app/tight_selection.py plan "$dataset" "$ZIPS/_deduped/$zip" \
            "$ZIPS/$book" "$seed" "$GATE_LINES" pair)
        prc=$?
        if [ "$prc" -eq 2 ]; then
            failures=$((failures + 1))
            echo "SKIP $dataset - planner error" >&2
            continue
        elif [ "$prc" -ne 0 ]; then
            exit "$prc"
        fi
        read -r tag gate_tag build_action pending <<< "$plan"
        [ -n "$pending" ] || { echo "SKIP $tag"; continue; }
        if [ "$build_action" = "build" ]; then
            mkdir -p "$WORK/.staging" || exit 1
            stage="$(mktemp -d "$WORK/.staging/${tag}.XXXXXX")" || exit 1
            "$PY" -u app/experiments/build_tight_dataset.py \
                --trained-zip "$ZIPS/_deduped/$zip" --source-dir "$ZIPS/$book" \
                --embeddings "$EMB" --out "$stage" --seed "$seed" \
                > "/tmp/tw_${tag}_build.log" 2>&1
            brc=$?
            echo "BUILD $tag rc=$brc"
            if [ "$brc" -ne 0 ]; then
                failures=$((failures + 1))
                rm -rf "$stage"
                continue
            fi
            "$PY" app/tight_selection.py publish "$stage" "$tag" \
                "$ZIPS/_deduped/$zip" "$ZIPS/$book" "$seed" "$dataset"
            pub_rc=$?
            if [ "$pub_rc" -eq 2 ]; then
                rm -rf "$stage"
                failures=$((failures + 1))
                echo "SKIP $dataset - publish error" >&2
                continue
            elif [ "$pub_rc" -ne 0 ]; then
                rm -rf "$stage"
                exit "$pub_rc"
            fi
        fi
        [ -f "$WORK/$tag/arms.json" ] || { echo "SKIP $tag - no arms"; continue; }
        for arm in $pending; do
            train_and_gate "$tag" "$gate_tag" "$arm"
        done
    done
done
if [ "$failures" -ne 0 ]; then
    echo "FAILED ROWS: $failures" >&2
    exit 1
fi
echo "ALL DONE"
