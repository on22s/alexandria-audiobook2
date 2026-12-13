#!/usr/bin/env bash
# Score the shipped (contaminated) adapter and its clean retrain on clips
# NEITHER has seen. Goal 2.7's blocked comparison, made fair.
#
# The holdout sets are rebuilt here rather than committed: they are 20 wavs per
# adapter and the builder is deterministic given its seed, so the manifest
# (holdout.json) is the artifact worth keeping and the audio is regenerated.
#
# Resumable: an existing artifact is skipped, so an interrupted run continues.
# Never write "rc=$?" after a command substitution - $(date) resets $? and the
# failure is recorded as a success (see the repo lint).
set -u
R="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$R" || exit 1
PY="$R/app/env/bin/python"
ZIPS="${ALEXANDRIA_ZIPS_DIR:-$HOME/Desktop/zips2}"
LINES=20

build_holdout() {
    local name="$1" zip="$2" book="$3"
    local dir="$R/ab_test_runtime/unseen_holdout/$name"
    if [ -s "$dir/val/metadata.jsonl" ]; then
        return 0
    fi
    "$PY" -u app/experiments/build_unseen_holdout.py \
        --trained-zip "$ZIPS/_deduped/$zip" \
        --source-dir "$ZIPS/$book" \
        --out "$dir" --lines "$LINES"
}

run_one() {
    local name="$1" adapter="$2" arm="$3"
    local out="$R/ab_test_runtime/experiments/unseen_gate__${name}__${arm}.json"
    if [ -s "$out" ]; then
        echo "SKIP $name/$arm"
        return 0
    fi
    if [ ! -f "$adapter/adapter_model.safetensors" ]; then
        echo "MISSING $name/$arm -> $adapter"
        return 1
    fi
    "$PY" -u app/experiments/verify_adapter_identity.py \
        --adapter "$adapter" \
        --dataset "$R/ab_test_runtime/unseen_holdout/$name" \
        --lines "$LINES" --out "$out" \
        > "/tmp/unseen_${name}_${arm}.log" 2>&1
    local rc=$?
    local stamp
    stamp="$(date -Is)"
    echo "[$stamp] DONE $name/$arm rc=$rc"
    return 0
}

source "$R/run_chains/lib/local_books.sh" || exit 1
rows=$(get_local_dataset_rows "$R" /dev/stdin "$PY" <<'EOF'
breathy_tenor_50s_m_fantasy	local_dataset_001.zip	local_source_001	ab_test_runtime/decontaminate/batch1/breathy_tenor_50s_m_fantasy/adapter
husky_tenor_30s_m_literary	local_dataset_029.zip	local_source_025	ab_test_runtime/retrain_honest/husky_tenor_30s_m_literary/adapter
husky_tenor_30s_m	local_dataset_062.zip	local_source_047	ab_test_runtime/retrain_honest/husky_tenor_30s_m/adapter
silky_baritone_40s_m_scifi	local_dataset_019.zip	local_source_018	ab_test_runtime/decontaminate/batch3/silky_baritone_40s_m_scifi/adapter
breathy_baritone_40s_m_military_2	local_dataset_032.zip	local_source_028	ab_test_runtime/decontaminate/batch1/breathy_baritone_40s_m_military_2/adapter
husky_baritone_40s_m_scifi	local_dataset_013.zip	local_source_012	ab_test_runtime/decontaminate/batch2/husky_baritone_40s_m_scifi/adapter
EOF
) || exit 1

while IFS=$'\t' read -r name zip book clean; do
    [ -z "$name" ] && continue
    if ! build_holdout "$name" "$zip" "$book"; then
        echo "SKIP $name - holdout refused"
        continue
    fi
    run_one "$name" "$R/lora_models/$name" shipped
    run_one "$name" "$R/$clean" clean
done <<< "$rows"
echo "ALL DONE"
