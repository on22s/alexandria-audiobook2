#!/usr/bin/env bash

SCRIPT_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" &> /dev/null && pwd)
source "$SCRIPT_DIR/../lib/local_books.sh" || exit 1
alternate=$(get_local_book "$SCRIPT_DIR/../.." local_book_b_alt_pair) || exit 1
PREP=${PREP:-"$SCRIPT_DIR/alexandria_preparer_rocm_compatible.py"}
PY=${PY:-"$SCRIPT_DIR/../alexandria-audiobook.git/app/env/bin/python"}
export PYTHONPATH="$SCRIPT_DIR:${PYTHONPATH:-}"
MODEL=${MODEL:-Qwen2.5-14B-Instruct-Q6_K.gguf}
AUDIO_DIR=${AUDIO_DIR:?Set AUDIO_DIR to the audiobook directory}
BOOKS_DIR=${BOOKS_DIR:?Set BOOKS_DIR to the source-book directory}
OUT_BASE=${OUT_BASE:?Set OUT_BASE to the output directory}

echo "[$(date)] Starting remaining batch — 5 narrators"

run_narrator() {
  local stem="$1"
  local audio="$2"
  local epub="$3"
  local output="$OUT_BASE/$stem/$stem"
  echo "[$(date)] === $stem ==="
  mkdir -p "$OUT_BASE/$stem"

  # First attempt (pass --resume if checkpoint already exists)
  $PY $PREP --audio "$audio" --model "$MODEL" --output "$output" --source "$epub" --resume
  local exit_code=$?

  # Auto-resume loop: retry up to 5 times on crash
  local attempt=1
  while [ $exit_code -ne 0 ] && [ $attempt -le 5 ]; do
    echo "[$(date)] WARNING: $stem crashed (exit $exit_code), auto-resuming (attempt $attempt/5)..."
    sleep 5
    $PY $PREP --audio "$audio" --model "$MODEL" --output "$output" --source "$epub" --resume
    exit_code=$?
    attempt=$((attempt + 1))
  done

  if [ $exit_code -ne 0 ]; then
    echo "[$(date)] ERROR: $stem failed after 5 resume attempts, skipping."
  else
    echo "[$(date)] DONE: $stem"
  fi
}

run_narrator \
  "local_source_005" \
  "$AUDIO_DIR/local_remaining_01_pair" \
  "$BOOKS_DIR/local_remaining_01_pair"

run_narrator \
  "local_source_046" \
  "$AUDIO_DIR/local_remaining_02_pair" \
  "$BOOKS_DIR/local_remaining_02_pair"

run_narrator \
  "local_source_045" \
  "$AUDIO_DIR/local_remaining_03_pair" \
  "$BOOKS_DIR/${alternate#*|}"

run_narrator \
  "local_source_017" \
  "$AUDIO_DIR/local_remaining_04_pair" \
  "$BOOKS_DIR/local_remaining_04_pair"

run_narrator \
  "local_source_010" \
  "$AUDIO_DIR/local_remaining_05_pair" \
  "$BOOKS_DIR/local_remaining_05_pair"

echo "[$(date)] All 5 narrators complete."
