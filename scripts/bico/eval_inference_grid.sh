#!/usr/bin/env bash
# Evaluate an inference-grid list on one fixed snapshot.
# Usage:
#   eval_inference_grid.sh SNAPSHOT TAU_ROUTE PREFIX "LABEL:STEPS" ["LABEL:STEPS"...]
# Example:
#   eval_inference_grid.sh snap.pt 0.2 t2medium \
#     "a05:[1.0,0.05,0.0]" "a10:[1.0,0.10,0.0]" "b80:[1.0,0.80,0.0]"
# LABEL is a short name; STEPS is a bracketed custom_t_steps list.
# Set DRY_RUN=1 to print planned generations without touching the GPU.
set -euo pipefail

if [ "$#" -lt 4 ]; then
  echo "Usage: $0 SNAPSHOT TAU_ROUTE PREFIX \"LABEL:STEPS\" [\"LABEL:STEPS\" ...]" >&2
  exit 2
fi

SNAP=$(cd "$(dirname "$1")" && pwd)/$(basename "$1")
if [ ! -f "$SNAP" ]; then
  echo "Snapshot not found: $SNAP" >&2
  exit 1
fi
TAU_ROUTE=$2
PREFIX=$3
shift 3
SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
ROOT=$(cd "$SCRIPT_DIR/../.." && pwd)
BASE=$ROOT/experiments/bico/v3-stage2-25k-eval

export CUDA_VISIBLE_DEVICES=0
export TORCH_HOME=/data/qiangchen/BAF/.cache/torch
export HF_HOME=/data/qiangchen/BAF/.cache/huggingface
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1
export PYTHONPATH=$ROOT

echo "INFER_GRID_START $(date -Is) snapshot=$SNAP tau=$TAU_ROUTE prefix=$PREFIX configs=$#"
for SPEC in "$@"; do
  LABEL=${SPEC%%:*}
  STEPS=${SPEC#*:}
  if [ -z "$LABEL" ] || [ "$LABEL" = "$STEPS" ]; then
    echo "ERROR bad spec (need LABEL:STEPS): $SPEC"
    continue
  fi
  NFE=$(awk -v s="$STEPS" 'BEGIN{n=gsub(/,/, ",", s); print n}')
  if [ "$NFE" -lt 1 ]; then
    echo "ERROR cannot infer NFE from steps: $SPEC"
    continue
  fi
  OUT="$BASE/infer-${PREFIX}-${LABEL}-10k"
  META="$BASE/infer-${PREFIX}-${LABEL}-10k-fidfdd.json"
  IMG_COUNT=0
  if [ -d "$OUT" ]; then
    IMG_COUNT=$(find "$OUT" -maxdepth 1 -type f -name '*.png' | wc -l)
  fi
  if [ -f "$META" ] && [ "$IMG_COUNT" -eq 10000 ]; then
    echo "SKIP $LABEL (already complete)"
    continue
  fi
  echo "--- config $LABEL NFE=$NFE steps=$STEPS $(date -Is) ---"
  if [ "${DRY_RUN:-0}" = "1" ]; then
    echo "DRY_RUN generate $OUT tau=$TAU_ROUTE NFE=$NFE steps=$STEPS"
    continue
  fi
  rm -rf "$OUT"
  if ! "$ROOT/env/bin/torchrun" --max-restarts=0 --standalone --nproc-per-node=1 "$ROOT/scripts/generate.py" \
    bico_inference.enabled=true \
    bico_inference.snapshot_path="$SNAP" \
    bico_inference.tau_route="$TAU_ROUTE" \
    bico_inference.use_ema=true \
    output_dir="$OUT" \
    seeds=0-9999 batch_size=32 \
    sampling=recflow sampling.sigma_noise=1 sampling.num_steps=$NFE \
    sampling.enable_trajectory_sampling=true \
    sampling.custom_t_steps="$STEPS" \
    hydra.run.dir="$OUT/.hydra" hydra.output_subdir=null; then
    echo "ERROR generation failed for $LABEL"
    continue
  fi
  NIMG=$(find "$OUT" -maxdepth 1 -type f -name '*.png' | wc -l)
  echo "--- generated $LABEL images=$NIMG ---"
  if [ "$NIMG" -ne 10000 ]; then
    echo "ERROR image count for $LABEL"
    continue
  fi
  cat "$OUT/bico_nfe.json" 2>/dev/null || true
  echo
  if ! bash "$ROOT/scripts/bico/evaluate_v3.sh" "$OUT" "$META" '[fid10k_full,dinofid10k_full]'; then
    echo "ERROR evaluation failed for $LABEL"
    continue
  fi
  echo "--- done $LABEL $(date -Is) ---"
  cat "$META" 2>/dev/null || true
  echo
done
echo "INFER_GRID_DONE $(date -Is)"
