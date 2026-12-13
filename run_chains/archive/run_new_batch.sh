#!/usr/bin/env bash

SCRIPT_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" &> /dev/null && pwd)
REPO=$(cd "$SCRIPT_DIR/../.." && pwd)
source "$SCRIPT_DIR/../lib/queue.sh"
source "$SCRIPT_DIR/../lib/local_books.sh" || exit 1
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

stems=()
for id in local_batch_{01..26}; do
  stem=$(get_local_book "$REPO" "$id") || exit 1
  stems+=("$stem")
done
for stem in "${stems[@]}"; do
  run_narrator "$stem"
done

echo "[$(date)] All 26 narrators complete."
