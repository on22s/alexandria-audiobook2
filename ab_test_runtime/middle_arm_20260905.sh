#!/usr/bin/env bash
# The third point on the curve: threshold or monotonic?
#
# The two-arm result says selection works - tight beat random on 34 of 52
# books, mean +0.056, Wilcoxon p=0.0007 - but HOW MUCH tighter the arm was does
# not predict how much it won by (r=-0.011, p=0.94). Two mechanisms fit that,
# and they differ in what you would actually do:
#
#   threshold   middle ~= tight > control  -> drop the worst clips, stop there
#   monotonic   tight > middle > control   -> tighten as hard as you can
#
# Only seed 20260905. A third arm answers a new question; a second seed adds
# repeats to one already answered.
#
# Resume only from verified selection gates. Never write "rc=$?" after a
# command substitution - $(date) resets $? (see the repo lint).
set -u
R="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$R" || exit 1
ZIPS="${ALEXANDRIA_ZIPS_DIR:-$HOME/Desktop/zips2}"
WORK="$R/ab_test_runtime/tight_selection"
LIST="$R/ab_test_runtime/tight_selection_books.json"
SEED=20260905

MAIN="$(git -C "$R" worktree list --porcelain 2>/dev/null | head -1 | awk '{print $2}')"
PY="$R/app/env/bin/python"; [ -x "$PY" ] || PY="$MAIN/app/env/bin/python"
[ -x "$PY" ] || { echo "no interpreter" >&2; exit 1; }
source "$R/run_chains/lib/local_books.sh" || exit 1
rows=$(get_local_dataset_rows "$R" "$LIST" "$PY") || exit 1
EMB="$R/dedup_analysis/embeddings_cache.pkl"
[ -s "$EMB" ] || EMB="$MAIN/dedup_analysis/embeddings_cache.pkl"
[ -s "$EMB" ] || { echo "no embedding cache" >&2; exit 1; }
export ALEXANDRIA_SIBLING_PYTHON="${ALEXANDRIA_SIBLING_PYTHON:-/home/fakemitch/pinokio/api/alexandria-audiobook.git/app/env/bin/python}"
[ -x "$ALEXANDRIA_SIBLING_PYTHON" ] || { echo "no speechbrain interpreter" >&2; exit 1; }
echo "interpreter: $PY"; echo "ecapa: $ALEXANDRIA_SIBLING_PYTHON"

GATE_LINES=6
EPOCHS=6; LR=1e-06; RANK=64; ALPHA=128; ACC=8

mapfile -t ENTRIES < <(printf '%s' "$rows")
echo "datasets: ${#ENTRIES[@]}"

failures=0
for entry in "${ENTRIES[@]}"; do
    IFS=$'\t' read -r dataset zip book <<< "$entry"
    plan=$("$PY" app/tight_selection.py plan "$dataset" "$ZIPS/_deduped/$zip" \
        "$ZIPS/$book" "$SEED" "$GATE_LINES" middle)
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
    art="$R/ab_test_runtime/experiments/tight_gate__${gate_tag}__middle.json"
    if [ "$build_action" = "build" ]; then
        "$PY" app/tight_selection.py prepare "$tag" "$ZIPS/_deduped/$zip" \
            "$ZIPS/$book" "$SEED" middle
        prep_rc=$?
        if [ "$prep_rc" -eq 2 ]; then
            failures=$((failures + 1))
            echo "SKIP $dataset - prepare error" >&2
            continue
        elif [ "$prep_rc" -ne 0 ]; then
            exit "$prep_rc"
        fi
        "$PY" -u app/experiments/build_middle_arm.py \
            --trained-zip "$ZIPS/_deduped/$zip" --source-dir "$ZIPS/$book" \
            --embeddings "$EMB" --out "$WORK/$tag" --seed "$SEED" \
            > "/tmp/mid_${tag}_build.log" 2>&1
        brc=$?
        echo "BUILD $tag rc=$brc"
        if [ "$brc" -ne 0 ]; then
            failures=$((failures + 1))
            continue
        fi
    fi
    [ -d "$WORK/$tag/middle" ] || { echo "SKIP $tag - no middle arm"; continue; }
    out="$WORK/$tag/middle/adapter"
    if [ ! -f "$out/adapter_model.safetensors" ]; then
        "$PY" -u app/train_lora.py --data_dir "$WORK/$tag/middle" \
            --output_dir "$out" --epochs "$EPOCHS" --lr "$LR" --lora_r "$RANK" \
            --lora_alpha "$ALPHA" --gradient_accumulation_steps "$ACC" \
            > "/tmp/mid_${tag}_train.log" 2>&1
        trc=$?; ts="$(date -Is)"
        echo "[$ts] TRAIN $tag/middle rc=$trc"
        [ -f "$out/adapter_model.safetensors" ] || { echo "  no adapter"; continue; }
    fi
    "$PY" -u app/experiments/verify_adapter_identity.py --adapter "$out" \
        --dataset "$WORK/$tag/middle" --lines "$GATE_LINES" --out "$art" \
        > "/tmp/mid_${gate_tag}_gate.log" 2>&1
    grc=$?; gs="$(date -Is)"
    echo "[$gs] GATE  $gate_tag/middle rc=$grc"
done
if [ "$failures" -ne 0 ]; then
    echo "FAILED ROWS: $failures" >&2
    exit 1
fi
echo "ALL DONE"
