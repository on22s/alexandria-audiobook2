#!/usr/bin/env bash

SCRIPT_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" &> /dev/null && pwd)
REPO=$(cd "$SCRIPT_DIR/../.." && pwd)
source "$SCRIPT_DIR/../lib/queue.sh"
PREP=${PREP:-"$REPO/alexandria_preparer_rocm_compatible.py"}
PY=${PY:-$(resolve_python "$REPO")} || { echo "No project interpreter found" >&2; exit 1; }
export PYTHONPATH="$REPO:${PYTHONPATH:-}"
MODEL=${MODEL:-Qwen2.5-14B-Instruct-Q6_K.gguf}
NEW_DIR=${NEW_DIR:?Set NEW_DIR to the directory containing paired WAV/EPUB files}
OUT_BASE=${OUT_BASE:?Set OUT_BASE to the output directory}

echo "[$(date)] Starting new batch — 26 narrators"

run_narrator() {
  local stem="$1"
  local audio="$NEW_DIR/$stem.wav"
  local epub="$NEW_DIR/$stem.epub"
  local output="$OUT_BASE/$stem/$stem"
  echo "[$(date)] === $stem ==="
  mkdir -p "$OUT_BASE/$stem"

  # First attempt
  "$PY" "$PREP" --audio "$audio" --model "$MODEL" --output "$output" --source "$epub"
  local exit_code=$?

  # Auto-resume loop: retry up to 5 times on crash, using --resume to skip completed work
  local attempt=1
  while [ $exit_code -ne 0 ] && [ $attempt -le 5 ]; do
    echo "[$(date)] WARNING: $stem crashed (exit $exit_code), auto-resuming (attempt $attempt/5)..."
    sleep 5
    "$PY" "$PREP" --audio "$audio" --model "$MODEL" --output "$output" --source "$epub" --resume
    exit_code=$?
    attempt=$((attempt + 1))
  done

  if [ $exit_code -ne 0 ]; then
    echo "[$(date)] ERROR: $stem failed after 5 resume attempts, skipping."
  else
    echo "[$(date)] DONE: $stem"
  fi
}

run_narrator "local_source_032]"
run_narrator "local_source_011]"
run_narrator "local_source_026]"
run_narrator "local_source_034]"
run_narrator "local_source_029]"
run_narrator "local_source_025]"
run_narrator "local_source_041]"
run_narrator "local_source_002]"
run_narrator "local_source_048]"
run_narrator "local_source_009]"
run_narrator "local_batch_11]"
run_narrator "local_source_014]"
run_narrator "local_source_012]"
run_narrator "local_source_019]"
run_narrator "local_source_023]"
run_narrator "local_source_043]"
run_narrator "local_batch_17]"
run_narrator "local_source_021]"
run_narrator "local_source_028]"
run_narrator "local_source_020]"
run_narrator "local_source_007]"
run_narrator "local_source_003]"
run_narrator "local_source_008]"
run_narrator "local_source_018]"
run_narrator "local_source_040]"
run_narrator "local_source_047]"

echo "[$(date)] All 26 narrators complete."
