#!/usr/bin/env bash
# Convert the released Memory Maze .npz-in-.zip dataset into the sharded WebDataset layout
# (shard-%06d.tar + dataset.json), one dataset per split:
#
#   train  <- every $DATA_DIR/train-part*.zip   ->  $OUT_ROOT/train
#   eval   <- $DATA_DIR/eval.zip                 ->  $OUT_ROOT/eval
#
# Resumable: re-run to continue (present shards are skipped). Pure I/O + numpy, no GPU.
#
#   ./scripts/convert_maze_zip.sh [eval|train|both]          # which split(s); default: both
#   DATA_DIR=/path/to/zips OUT_ROOT=/path/to/out JOBS=32 ./scripts/convert_maze_zip.sh eval
#   DEPTH=true JOBS=8 ./scripts/convert_maze_zip.sh eval      # also store raycast z-depth (GPU node)
#
# Convert `train` only after every train-part*.zip has finished downloading:
# build_manifest sorts the parts and assigns global episode indices in that order, so
# converting a partial set and re-running after more parts arrive would shift indices and
# desync the resumable skip. eval.zip is a single file, so it is always safe to convert.
#
# Requires the project .venv (uv sync once). For many-core / multi-node conversion, wrap
# `uv run mmz-convert-zip` in a SLURM array with num_workers= / worker_id=.
set -euo pipefail
cd "$(dirname "$0")/.."

SPLIT="${1:-both}"
DATA_DIR="${DATA_DIR:-data}"   # relative to the repo root
OUT_ROOT="${OUT_ROOT:-$DATA_DIR/memory-maze-15x15}"
JOBS="${JOBS:-16}"
DEPTH="${DEPTH:-true}"   # include_depth: raycast per-frame z-depth (torch; GPU-heavy, keep JOBS small on 1 GPU)

convert_eval() {
  if [ -f "$DATA_DIR/eval.zip" ]; then
    echo "==== $(date '+%H:%M:%S') converting eval -> $OUT_ROOT/eval (depth=$DEPTH) ===="
    uv run --no-sync mmz-convert-zip inputs="[$DATA_DIR/eval.zip]" \
      output_dir="$OUT_ROOT/eval" jobs="$JOBS" include_depth="$DEPTH"
  else
    echo "no $DATA_DIR/eval.zip found; skipping eval split"
  fi
}

convert_train() {
  shopt -s nullglob
  local train_zips=("$DATA_DIR"/train-part*.zip)
  shopt -u nullglob
  if [ ${#train_zips[@]} -gt 0 ]; then
    echo "==== $(date '+%H:%M:%S') converting train (${#train_zips[@]} zip parts) -> $OUT_ROOT/train (depth=$DEPTH) ===="
    printf '     part: %s\n' "${train_zips[@]}"
    local list; list=$(IFS=,; echo "${train_zips[*]}")
    uv run --no-sync mmz-convert-zip inputs="[$list]" \
      output_dir="$OUT_ROOT/train" jobs="$JOBS" include_depth="$DEPTH"
  else
    echo "no $DATA_DIR/train-part*.zip found; skipping train split"
  fi
}

case "$SPLIT" in
  eval)  convert_eval ;;
  train) convert_train ;;
  both)  convert_train; convert_eval ;;
  *) echo "usage: $0 [eval|train|both]" >&2; exit 1 ;;
esac

echo "==== $(date '+%H:%M:%S') conversion ($SPLIT) done ===="
